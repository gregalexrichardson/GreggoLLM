#!/usr/bin/env python3
"""Train a decoder-only language model on prepared token streams."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

# Support running this file directly from any working directory.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
from Training.optimizers import Optimizers
from Model.model import LanguageModel, ModelConfig


def get_batch(tokens, batch_size, context_length, rng):
    """Sample windows and return input/next-token target tensors on the CPU."""
    if batch_size <= 0 or context_length <= 0:
        raise ValueError("batch_size and context_length must be positive")
    if len(tokens) <= context_length:
        raise ValueError("Token stream must contain at least context_length + 1 tokens")
    # The last valid start is len(tokens) - context_length - 1.
    starts = rng.integers(0, len(tokens) - context_length, size=batch_size)
    windows = np.stack([tokens[start:start + context_length + 1] for start in starts])
    # Embeddings and cross entropy require integer indices of type torch.long.
    x = torch.from_numpy(windows[:, :-1].astype(np.int64))
    targets = torch.from_numpy(windows[:, 1:].astype(np.int64))
    return x, targets


def load_data(phase, config):
    directory = PROJECT_DIR / "Data" / "prepared" / phase
    with (directory / "metadata.json").open(encoding="utf-8") as file:
        metadata = json.load(file)
    if metadata["phase"] != phase:
        raise ValueError("Prepared data phase does not match the requested phase")
    if metadata["dtype"] != "uint16" or metadata["byte_order"] != "little":
        raise ValueError("Expected little-endian uint16 prepared data")
    if metadata["vocab_size"] != config.vocab_size:
        raise ValueError("Model vocabulary size does not match the prepared data")
    with (PROJECT_DIR / "Tokenizer" / "tokenizer.json").open("rb") as file:
        tokenizer_hash = hashlib.file_digest(file, "sha256").hexdigest()
    if tokenizer_hash != metadata["tokenizer_sha256"]:
        raise ValueError("Current tokenizer does not match the prepared data")
    streams = {}
    for split in ("train", "validation"):
        path = directory / f"{split}.bin"
        expected = metadata["splits"][split]["tokens"]
        if path.stat().st_size != expected * 2:
            raise ValueError(f"{path} size does not match metadata")
        if expected <= config.context_length:
            raise ValueError(
                f"{split} has {expected} tokens; need at least {config.context_length + 1}. "
                "Use a larger prepared dataset or a shorter context length."
            )
        streams[split] = np.memmap(path, dtype="<u2", mode="r")
    return streams, metadata


@torch.no_grad()
def evaluate(model, tokens, batch_size, context_length, device, batches, seed):
    # Reset the evaluation RNG each time so results use the same windows.
    rng = np.random.default_rng(seed)
    model.eval()
    losses = []
    for _ in range(batches):
        x, targets = get_batch(tokens, batch_size, context_length, rng)
        _, loss = model(x.to(device), targets.to(device))
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def save_checkpoint(path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    # A temporary file in the same directory makes replacement atomic.
    fd, name = tempfile.mkstemp(prefix=".checkpoint-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as file:
            torch.save(checkpoint, file)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def train(args):
    config = ModelConfig(context_length=args.context_length, d_model=args.d_model,
                         n_layers=args.n_layers, n_heads=args.n_heads)
    streams, metadata = load_data(args.phase, config)
    checkpoint_path = args.checkpoint or PROJECT_DIR / "checkpoints" / args.phase / "latest.pt"
    if checkpoint_path.exists() and not args.resume:
        raise FileExistsError(f"Checkpoint exists: {checkpoint_path}. Use --resume or choose --checkpoint.")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LanguageModel(config).to(device)
    optimizer = Optimizers(model, args.learning_rate, args.muon_learning_rate)
    start_step = 0
    if args.resume:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"No checkpoint to resume: {checkpoint_path}")
        # Load only checkpoints you trust: torch.load can deserialize Python objects.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["model_config"] != asdict(config):
            raise ValueError("Model configuration differs from the checkpoint")
        if checkpoint["phase"] != args.phase or checkpoint["tokenizer_sha256"] != metadata["tokenizer_sha256"]:
            raise ValueError("Checkpoint phase or tokenizer does not match the prepared data")
        if checkpoint["batch_size"] != args.batch_size or checkpoint["learning_rate"] != args.learning_rate:
            raise ValueError("Batch size or learning rate differs from the checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]
        rng.bit_generator.state = checkpoint["data_rng_state"]
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda" and checkpoint["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        del checkpoint
        if args.max_steps <= start_step:
            raise ValueError(f"--max-steps must be greater than checkpoint step {start_step}")

    print(f"Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    model.train()
    for step in range(start_step + 1, args.max_steps + 1):
        x, targets = get_batch(streams["train"], args.batch_size, config.context_length, rng)
        model.zero_grad(set_to_none=True)
        _, loss = model(x.to(device), targets.to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if step == 1 or step % args.eval_interval == 0 or step == args.max_steps:
            val_loss = evaluate(model, streams["validation"], args.batch_size,
                                config.context_length, device, args.eval_batches, args.seed + 1)
            print(f"step {step}/{args.max_steps}: train loss {loss.item():.4f}; validation loss {val_loss:.4f}", flush=True)
            save_checkpoint(checkpoint_path, {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                "model_config": asdict(config), "phase": args.phase,
                "tokenizer_sha256": metadata["tokenizer_sha256"], "batch_size": args.batch_size,
                "learning_rate": args.learning_rate, "data_rng_state": rng.bit_generator.state,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            })
            print(f"Saved checkpoint: {checkpoint_path}", flush=True)


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    defaults = ModelConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("1K", "1M", "10M", "100M", "1B"))
    parser.add_argument("--max-steps", type=positive_int, required=True, help="total steps, including resumed steps")
    parser.add_argument("--batch-size", type=positive_int, default=10)
    parser.add_argument("--context-length", type=positive_int, default=defaults.context_length)
    parser.add_argument("--d-model", type=positive_int, default=defaults.d_model)
    parser.add_argument("--n-layers", type=positive_int, default=defaults.n_layers)
    parser.add_argument("--n-heads", type=positive_int, default=defaults.n_heads)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--muon-learning-rate", type=float,
                        help="Muon base rate (default: saved Muon rate or --learning-rate)")
    parser.add_argument("--eval-interval", type=positive_int, default=100)
    parser.add_argument("--eval-batches", type=positive_int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, help="checkpoint path (default: checkpoints/PHASE/latest.pt)")
    parser.add_argument("--resume", action="store_true", help="resume the specified checkpoint")
    args = parser.parse_args()
    if not 0 < args.learning_rate < float("inf"):
        parser.error("--learning-rate must be positive and finite")
    if args.muon_learning_rate is not None and not 0 < args.muon_learning_rate < float("inf"):
        parser.error("--muon-learning-rate must be positive and finite")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    train(args)


if __name__ == "__main__":
    main()
