"""PyTorch bindings for the Rust driver. Keep the model definition in Model/model.py."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import train


class HalfLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        matrix = x.reshape(-1, weight.shape[1]).contiguous()
        ctx.save_for_backward(matrix, weight)
        ctx.shape = x.shape
        output = hgemm(matrix, weight, False, True)
        if bias is not None:
            output.add_(bias)
        return output.view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad = grad.reshape(-1, weight.shape[0]).contiguous()
        dx = hgemm(grad, weight, False, False).view(ctx.shape)
        dw = hgemm(grad, x, True, False)
        db = grad.sum(0) if ctx.needs_input_grad[2] else None
        return dx, dw, db


def project(layer, x):
    return HalfLinear.apply(x, layer.weight, layer.bias)


def views(flat, parameters):
    offset = 0
    for p in parameters:
        yield flat[offset:offset + p.numel()].view_as(p)
        offset += p.numel()
    assert offset == flat.numel()


class Replica:
    def __init__(self, model, device, batch, total, fp32_accumulation):
        self.device = device
        with torch.cuda.device(device):
            self.model = deepcopy(model).half().to(device)
            for layer in self.model.modules():
                if not fp32_accumulation and type(layer) is torch.nn.Linear:
                    layer.forward = project.__get__(layer)
            params = list(self.model.parameters())
            self.weights = torch.nn.utils.parameters_to_vector(params).detach()
            self.grads = torch.zeros_like(self.weights)
            for p, w, g in zip(params, views(self.weights, params), views(self.grads, params)):
                p.data = w
                p.grad = g
            self.x = torch.zeros((batch, model.config.context_length), dtype=torch.long, device=device)
            self.y = torch.zeros_like(self.x)
            self.multiplier = torch.ones((), device=device)
            self.fraction = batch / total
            self.graph = None

    def backward(self):
        self.grads.zero_()
        _, self.loss = self.model(self.x, self.y)
        (self.loss * self.multiplier).backward()

    def capture(self, x, y):
        with torch.cuda.device(self.device):
            self.x.copy_(x)
            self.y.copy_(y)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.backward()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.backward()

    def launch(self, x, y, scale):
        with torch.cuda.device(self.device):
            self.x.copy_(x, non_blocking=True)
            self.y.copy_(y, non_blocking=True)
            self.multiplier.fill_(scale * self.fraction)
            self.graph.replay()


class Backend:
    def __init__(self, args, devices):
        self.args = args
        self.devices = devices
        device = devices[0]
        torch.cuda.set_device(device)
        torch.set_num_threads(4)
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(not args.fp32_accumulation)
        torch.manual_seed(args.seed)
        self.rng = np.random.default_rng(args.seed)
        self.config = train.ModelConfig(context_length=args.context_length, d_model=args.d_model,
                                       n_layers=args.n_layers, n_heads=args.n_heads)
        self.streams, self.metadata = train.load_data(args.phase, self.config)
        self.path = Path(args.checkpoint) if args.checkpoint else (
            train.PROJECT_DIR / "checkpoints" / args.phase / "latest.pt")
        if not args.benchmark and not args.resume and self.path.exists():
            raise FileExistsError(f"{self.path} exists. Use --resume or choose --checkpoint.")
        self.signature = dict(model_config=asdict(self.config), phase=args.phase,
                              tokenizer_sha256=self.metadata["tokenizer_sha256"],
                              batch_size=args.batch_size, learning_rate=args.learning_rate)
        self.master = train.LanguageModel(self.config)
        params = list(self.master.parameters())
        self.w = torch.nn.utils.parameters_to_vector(params).detach().to(device)
        self.m = torch.zeros_like(self.w)
        self.v = torch.zeros_like(self.w)
        self.step = 0
        self.scale = 1024.
        if args.resume:
            state = torch.load(self.path, map_location="cpu", weights_only=True)
            for key, expected in self.signature.items():
                if state[key] != expected:
                    raise ValueError(f"Checkpoint mismatch for {key}")
            self.master.load_state_dict(state["model"])
            self.w.copy_(torch.nn.utils.parameters_to_vector(params).detach())
            opt = state["optimizer"]
            ids = opt["param_groups"][0]["params"]
            for buf, name in [(self.m, "exp_avg"), (self.v, "exp_avg_sq")]:
                buf.copy_(torch.cat([opt["state"][i][name].flatten() for i in ids]))
            self.step = state["step"]
            self.scale = state.get("loss_scale", self.scale)
            self.rng.bit_generator.state = state["data_rng_state"]
            torch.set_rng_state(state["torch_rng_state"])
            if state["cuda_rng_state"]:
                torch.cuda.set_rng_state_all(state["cuda_rng_state"])
            del state, opt
        self.replicas = [Replica(self.master, d, size, args.batch_size, args.fp32_accumulation)
                         for d, size in zip(devices, self.sizes())]
        self.peer = torch.empty_like(self.replicas[0].grads) if len(devices) == 2 else None
        self.partials = torch.empty(8192, device=device)
        self.stream = torch.cuda.current_stream().cuda_stream
        # The CUDA kernels require dense FP32 master state and dense FP16 replicas.
        for t in [self.w, self.m, self.v, self.partials]:
            assert t.dtype == torch.float32 and t.is_contiguous()
        for r in self.replicas:
            assert r.weights.dtype == torch.float16 and r.weights.is_contiguous()

    def sizes(self):
        n = self.args.batch_size
        return [n] if len(self.devices) == 1 else [(n + 1) // 2, n // 2]

    def batches(self, split, rng):
        x, y = train.get_batch(self.streams[split], self.args.batch_size,
                               self.args.context_length, rng)
        return list(zip(x.split(self.sizes()), y.split(self.sizes())))

    def prepare(self):
        batches = self.batches("train", deepcopy(self.rng))
        rng = torch.cuda.get_rng_state_all()
        for r, (x, y) in zip(self.replicas, batches):
            r.capture(x, y)
        torch.cuda.set_rng_state_all(rng)

    def sample(self):
        self.batch = self.batches("train", self.rng)

    def gather(self):
        if self.peer is not None:
            self.peer.copy_(self.replicas[1].grads, non_blocking=True)

    def broadcast(self):
        if self.peer is not None:
            self.replicas[1].weights.copy_(self.replicas[0].weights, non_blocking=True)

    def loss(self):
        return sum(r.loss.item() * r.fraction for r in self.replicas)

    @torch.no_grad()
    def evaluate(self):
        rng = np.random.default_rng(self.args.seed + 1)
        for r in self.replicas:
            r.model.eval()
        total = 0.
        for _ in range(self.args.eval_batches):
            losses = []
            for r, (x, y) in zip(self.replicas, self.batches("validation", rng)):
                with torch.cuda.device(r.device):
                    losses.append(r.model(x.to(r.device), y.to(r.device))[1])
            total += sum(loss.item() * r.fraction for loss, r in zip(losses, self.replicas))
        for r in self.replicas:
            r.model.train()
        return total / self.args.eval_batches

    def save(self, step, scale):
        params = list(self.master.parameters())
        torch.nn.utils.vector_to_parameters(self.w.cpu(), params)
        optimizer = torch.optim.AdamW(params, lr=self.args.learning_rate, weight_decay=0.1)
        for p, m, v in zip(params, views(self.m.cpu(), params), views(self.v.cpu(), params)):
            optimizer.state[p] = dict(step=torch.tensor(float(step)), exp_avg=m, exp_avg_sq=v)
        train.save_checkpoint(self.path, dict(
            **self.signature, model=self.master.state_dict(), optimizer=optimizer.state_dict(),
            step=step, loss_scale=scale, data_rng_state=self.rng.bit_generator.state,
            torch_rng_state=torch.get_rng_state(), cuda_rng_state=torch.cuda.get_rng_state_all()))
