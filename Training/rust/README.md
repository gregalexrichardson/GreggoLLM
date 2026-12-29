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

## Continuing an AdamW run with Muon

Both trainers use [the same optimizer implementation](../optimizers.py).
Muon updates the combined QKV projection, attention output and both feed-forward
weights in each block. AdamW updates all biases, normalization parameters and
embeddings, including the tied language model head. Clipping uses one global
norm before either optimizer steps.

Muon uses FP32 Nesterov momentum (0.95), five Newton-Schulz iterations and
decoupled weight decay (0.1). Its base rate defaults to `--learning-rate`.
The matrix update scales that rate by `0.2 * sqrt(max(rows, columns))`
to approximate AdamW's update RMS. The decay uses the unscaled base rate.
Use `--muon-learning-rate` to set a separate base rate on a new run or at
migration. Subsequent resumes restore it automatically.

On `--resume`, a single-group AdamW checkpoint is migrated in memory.
The retained AdamW parameters keep their moments and step counters. Muon
starts with zero momentum. The next save writes both optimizer states to the
selected path. Copy the original first if you want to keep an AdamW baseline.
Keep the original architecture, phase, batch size and AdamW rate.

For the 1M checkpoint with two 32-wide blocks, continue to 100 total steps
with either command, choosing a higher target if already at step 100.

```bash
args=(1M --resume --checkpoint checkpoints/1M/muon.pt --max-steps 100
      --context-length 16 --d-model 32 --n-layers 2 --n-heads 4 --batch-size 2)
.venv/bin/python Training/train.py "${args[@]}"
# Alternatively, on the dual P100 machine
Training/train-rs "${args[@]}" --mode parallel
```

Run `.venv/bin/python Training/test_optimizers.py` for CPU checks of migration
and the flat-buffer update used by the Rust driver.

## Historical AdamW benchmark on the prepared 100M stream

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
  master and both optimizer states. generate.py only needs the model.
* Each GPU replays a fixed-shape forward/backward CUDA graph. Standard
  Linear layers use Rust cuBLAS HGEMM bindings by default. Half accumulation
  can lose precision on long reductions. Use `--fp32-accumulation` to keep
  half weights and activations while using PyTorch's wider linear reductions
  and disabling reduced precision math attention. Cross-entropy runs in FP32.
* GPU 0 gathers GPU 1's flat FP16 gradients in parallel mode. update.cu
  sums in FP32, computes the global norm and writes clipped gradients
  into a flat FP32 buffer. The backend updates the FP32 master through
  per-parameter views and copies it to FP16 for replay and peer copy. Nonfinite gradients halve the loss scale and retry the batch.
* Keep the model's (inputs, targets) to (logits, mean loss) interface,
  dense trainable parameters and static capture-safe operations. Changes
  to the block stack then carry over automatically. Dynamic control flow,
  mutable running statistics, frozen parameters or new optimizer groups
  require adapting the bridge. Add new config flags in src/main.rs and
  backend.py. Run `.venv/bin/python Training/rust/test_training.py` to
  check odd-batch gradients, resume consistency and checkpoint interchange.
