"""CPU checks for migration and the Rust trainer's flat master buffers."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train
from rust.backend import Backend


class OptimizerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = train.LanguageModel(train.ModelConfig(
            vocab_size=32, context_length=8, d_model=8, n_heads=2, n_layers=2))

    def test_partition_and_legacy_resume(self):
        model = self.model
        legacy = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        legacy.step()
        opt = train.Optimizers(model, 3e-4)
        opt.load_state_dict(legacy.state_dict())
        matrices = set(opt.muon.param_groups[0]["params"])
        adam = set(opt.adam.param_groups[0]["params"])
        self.assertEqual(matrices, {p for name, p in model.named_parameters()
                                    if name.startswith("blocks.") and p.ndim == 2})
        self.assertEqual(len(matrices), 8)
        self.assertEqual(adam, set(model.parameters()) - matrices)
        self.assertIn(model.output.weight, adam)
        self.assertFalse(opt.muon.state)
        for p in adam:
            torch.testing.assert_close(opt.adam.state[p], legacy.state[p])
        opt.step()
        for p in matrices:
            torch.testing.assert_close(opt.muon.state[p]["momentum_buffer"], p.grad * .05)

    def test_flat_update_matches_python_after_resume(self):
        model = self.model
        opt = train.Optimizers(model, 3e-4, 6e-4)
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        opt.step()
        backend = Backend.__new__(Backend)
        backend.master = deepcopy(model)
        backend.args = SimpleNamespace(learning_rate=3e-4, muon_learning_rate=None)
        backend.bind_optimizer()
        backend.replicas = [SimpleNamespace(weights=torch.empty_like(backend.w, dtype=torch.half))]
        backend.optimizer.load_state_dict(deepcopy(opt.state_dict()))
        for _ in range(2):
            for p in model.parameters():
                p.grad = torch.randn_like(p)
            backend.gradients.copy_(torch.cat([p.grad.flatten() for p in model.parameters()]))
            backend.update()
            opt.step()
            expected = torch.nn.utils.parameters_to_vector(model.parameters())
            torch.testing.assert_close(backend.w, expected, atol=0, rtol=0)
            torch.testing.assert_close(backend.replicas[0].weights, expected.half())
            torch.testing.assert_close(backend.optimizer.state_dict(), opt.state_dict())


if __name__ == "__main__":
    unittest.main()
