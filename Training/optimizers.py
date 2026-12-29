"""Shared FP32 optimizer updates for train.py and the P100 trainer."""
import math

import torch


def orthogonalize(update):
    """Five Newton-Schulz iterations, forming the smaller Gram matrix."""
    # FP32 works on Pascal GPUs without native BF16 support.
    tall = update.size(0) > update.size(1)
    x = update.T if tall else update
    x = x / (x.norm() + 1e-7)
    for _ in range(5):
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        x = torch.addmm(x, poly, x, beta=3.4445)
    return x.T if tall else x


class Muon(torch.optim.Optimizer):
    """Nesterov Muon with AdamW RMS matching and decoupled weight decay."""

    def __init__(self, params, lr):
        super().__init__(params, dict(lr=lr, momentum=0.95, weight_decay=0.1))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, beta = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.lerp_(p.grad, 1 - beta)
                direction = orthogonalize(p.grad.lerp(buf, beta))
                scale = 0.2 * math.sqrt(max(p.shape))
                p.mul_(1 - lr * group["weight_decay"]).add_(direction, alpha=-lr * scale)


class Optimizers:
    def __init__(self, model, learning_rate, muon_learning_rate=None):
        # Only block linear weights. The LM head shares the token embedding.
        matrices = {layer.weight for layer in model.blocks.modules()
                    if isinstance(layer, torch.nn.Linear)}
        params = list(model.parameters())
        self.adam_indices = [i for i, p in enumerate(params) if p not in matrices]
        self.param_count = len(params)
        self.adam = torch.optim.AdamW([params[i] for i in self.adam_indices],
                                      lr=learning_rate, weight_decay=0.1)
        self.muon = Muon([p for p in params if p in matrices],
                         learning_rate if muon_learning_rate is None else muon_learning_rate)
        self.requested_lr = muon_learning_rate

    def step(self):
        self.adam.step()
        self.muon.step()

    def state_dict(self):
        return {"adamw": self.adam.state_dict(), "muon": self.muon.state_dict()}

    def load_state_dict(self, saved):
        if "param_groups" in saved:
            # Legacy trainers used one AdamW group in model.parameters() order.
            group, = saved["param_groups"]
            if len(group["params"]) != self.param_count:
                raise ValueError("Legacy AdamW parameter count differs from the model")
            ids = [group["params"][i] for i in self.adam_indices]
            self.adam.load_state_dict({
                "param_groups": [dict(group, params=ids)],
                "state": {i: saved["state"][i] for i in ids},
            })
            print("Migrated AdamW checkpoint. Starting Muon with zero momentum.", flush=True)
        else:
            if (self.requested_lr is not None and
                    saved["muon"]["param_groups"][0]["lr"] != self.requested_lr):
                raise ValueError("Muon learning rate differs from the checkpoint")
            self.adam.load_state_dict(saved["adamw"])
            self.muon.load_state_dict(saved["muon"])
