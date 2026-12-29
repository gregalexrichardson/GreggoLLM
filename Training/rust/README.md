# P100 trainer

Use `Training/train-rs` in place of `python Training/train.py`. The launcher
builds the locked release binary with Cargo, nvcc and the repo's Python
environment. It defaults to `CUDA_HOME=/opt/cuda` (12.9) and
`PYO3_PYTHON=$repo/.venv/bin/python` with requirements.txt installed.
The executable embeds CPython. The wrapper loads CUDA 12.9 runtime and
cuBLAS ahead of the pinned PyTorch 2.8 cu126 wheel's bundled libraries.
Keep a PyTorch build with sm_60 support. This trainer requires CUDA.

From the repo root, choose a new checkpoint or pass `--resume` to continue
one you trust. As in train.py, max steps includes previous updates.

```bash
# One model, global batch 10 split across both cards
Training/train-rs 100M --mode parallel --max-steps 1000 --checkpoint checkpoints/100M/dual.pt

# Two independent models, batch 10 each, seeds 42 and 43
Training/train-rs 100M --mode separate --max-steps 1000 --checkpoint checkpoints/100M/run

# One job on the second card
Training/train-rs 100M --gpu 1 --max-steps 1000 --checkpoint checkpoints/100M/solo.pt
```

Single is the default. Single and parallel use the original default checkpoint
path. Separate appends `.gpu0.pt` and `.gpu1.pt` to the supplied or default
path, including on resume. Each child has its own optimizer and sampler.
Use two single commands for different hyperparameters. GPU indices are local
to CUDA_VISIBLE_DEVICES. Parallel needs at least two examples and weights the
two mean losses by local batch size, including for odd batches.

## Benchmark on the prepared 100M stream

```bash
.venv/bin/python Training/rust/baseline.py
for mode in single parallel separate; do
    Training/train-rs 100M --mode "$mode" --benchmark --max-steps 13
done
Training/train-rs 100M --mode parallel --benchmark --max-steps 13 --fp32-accumulation
```

Measured on two 16 GB PCIe P100s. The default 98,032,128 parameter model
used 512 tokens per sequence and 10 sequences per update per job. Each
measurement covers 10 synchronized training steps (51,200 tokens) after
three warmup steps, excluding startup, graph capture, validation and saving.
Benchmark mode never saves. These short runs measure throughput, not convergence.

| Run | Tokens/s | Last train loss |
| --- | ---: | ---: |
| train.py FP32, GPU 0 | 8,346 | 7.1430 |
| Single FP16, GPU 0 | 15,068 | 7.2305 |
| Parallel FP16 | 23,091 | 7.2050 |
| Separate FP16, GPU 0 | 15,035 | 7.2305 |
| Separate FP16, GPU 1 (seed 43) | 15,296 | 7.7615 |
| Single with FP32 accumulation | 9,217 | 7.1431 |
| Parallel with FP32 accumulation | 15,448 | 7.1430 |

A longer parallel FP16 run with `--max-steps 53` measured 23,023 tokens/s
over 50 timed updates (256,000 tokens in 11.119 s), ending at train loss 6.7354.

## Implementation and extension

* Rust owns the CLI, worker processes, training loop, graph dispatch, loss
  scaling, clipping, optimizer scheduling, evaluation cadence and timing.
  The PyO3 bridge in backend.py reuses train.py data validation and sampling,
  atomic saves and the model in Model/model.py. Checkpoints store the FP32
  master and standard AdamW state for train.py and generate.py.
* Each GPU replays a fixed-shape forward/backward CUDA graph. Standard
  Linear layers use Rust cuBLAS HGEMM bindings by default. Half accumulation
  can lose precision on long reductions. Use `--fp32-accumulation` to keep
  half weights and activations while using PyTorch's wider linear reductions
  and disabling reduced precision math attention. Cross-entropy runs in FP32.
* GPU 0 gathers GPU 1's flat FP16 gradients in parallel mode. update.cu
  sums in FP32, computes the global norm and applies clipped AdamW with
  FP32 weights and moments. It writes FP16 weights for the next replay and
  peer copy. Nonfinite gradients halve the loss scale and retry the batch.
* Keep the model's (inputs, targets) to (logits, mean loss) interface,
  dense trainable parameters and static capture-safe operations. Changes
  to the block stack then carry over automatically. Dynamic control flow,
  mutable running statistics, frozen parameters or new optimizer groups
  require adapting the bridge. Add new config flags in src/main.rs and
  backend.py. Run `.venv/bin/python Training/rust/test_training.py` to
  check odd-batch gradients, resume consistency and checkpoint interchange.
