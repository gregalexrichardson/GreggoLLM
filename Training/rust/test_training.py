"""Integration checks using the prepared 100M stream and both P100s."""
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[2]
RUST = [str(ROOT / "Training/train-rs")]
PYTHON = [sys.executable, str(ROOT / "Training/train.py")]


def run(command, path, steps, *extra):
    subprocess.run([*command, "100M", "--max-steps", str(steps), "--checkpoint", str(path),
                    "--context-length", "32", "--d-model", "64", "--n-layers", "1",
                    "--n-heads", "2", "--batch-size", "3", "--eval-batches", "1",
                    *extra], check=True)
    return torch.load(path, map_location="cpu", weights_only=True)


def test_training():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "rust.pt"
        ref = Path(directory) / "python.pt"
        first = run(RUST, path, 1, "--mode", "parallel")
        expected = run(PYTHON, ref, 1)
        assert first["data_rng_state"] == expected["data_rng_state"]
        # Both first moments reflect weighted, globally clipped gradients.
        for name, key in [("adamw", "exp_avg"), ("muon", "momentum_buffer")]:
            for index, state in first["optimizer"][name]["state"].items():
                target = expected["optimizer"][name]["state"][index]
                torch.testing.assert_close(state[key], target[key], atol=2e-5, rtol=.03)
        resumed = run(RUST, path, 2, "--resume", "--mode", "parallel")
        full = run(RUST, Path(directory) / "full.pt", 2, "--mode", "parallel")
        for key, value in resumed["model"].items():
            torch.testing.assert_close(value, full["model"][key])
        assert run(PYTHON, path, 3, "--resume")["step"] == 3
        assert run(RUST, ref, 2, "--resume")["step"] == 2


if __name__ == "__main__":
    test_training()
