import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "system"))

from astra import qad_loss
from client import local_training
from utils.fl_math import (
    apply_bin_distance_gradients_,
    fake_quantize_model_weights_,
    restore_master_weights_,
    symmetric_fake_quantize,
)


class QuantizationAwareDistillationTests(unittest.TestCase):
    def test_pure_qad_matches_manual_kl(self):
        student = torch.nn.Linear(3, 2, bias=False)
        reference = {name: p.detach().clone() for name, p in student.named_parameters()}
        x = torch.tensor([[1.0, -1.0, 0.5], [0.0, 1.0, 2.0]])
        student_logits = student(x)
        teacher_logits = student_logits.detach() + torch.tensor([[0.2, -0.1], [-0.3, 0.4]])

        actual = qad_loss(student_logits, teacher_logits, student, reference, 0.0,
                          beta=0.7, temperature=1.0)
        expected = 0.7 * F.kl_div(
            F.log_softmax(student_logits, dim=1),
            F.softmax(teacher_logits, dim=1), reduction="batchmean")
        self.assertTrue(torch.allclose(actual, expected))

    def test_hybrid_qad_adds_cross_entropy(self):
        student = torch.nn.Linear(2, 2)
        reference = {name: p.detach().clone() for name, p in student.named_parameters()}
        logits = student(torch.eye(2))
        teacher_logits = logits.detach().clone()
        labels = torch.tensor([0, 1])
        actual = qad_loss(logits, teacher_logits, student, reference, 0.0,
                          beta=1.0, labels=labels, ce_weight=0.5)
        self.assertTrue(torch.allclose(actual, 0.5 * F.cross_entropy(logits, labels)))

    def test_fake_quant_restores_master_weights(self):
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
        original = {name: p.detach().clone() for name, p in model.named_parameters()}
        backups = fake_quantize_model_weights_(model, bits=4, layer_policy="all")
        self.assertTrue(any(not torch.equal(p, original[name])
                            for name, p in model.named_parameters() if name.endswith("weight")))
        restore_master_weights_(model, backups)
        for name, param in model.named_parameters():
            self.assertTrue(torch.equal(param, original[name]))

    def test_hidden_policy_preserves_first_and_last_weights(self):
        model = torch.nn.Sequential(
            torch.nn.Linear(3, 4), torch.nn.ReLU(),
            torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
        original = {name: p.detach().clone() for name, p in model.named_parameters()}
        backups = fake_quantize_model_weights_(model, bits=4, layer_policy="hidden")
        self.assertNotIn("0.weight", backups)
        self.assertIn("2.weight", backups)
        self.assertNotIn("3.weight", backups)
        self.assertTrue(torch.equal(model[0].weight, original["0.weight"]))
        self.assertTrue(torch.equal(model[3].weight, original["3.weight"]))

    def test_bin_distance_strength_zero_is_noop(self):
        model = torch.nn.Linear(3, 2, bias=False)
        model.weight.grad = torch.ones_like(model.weight)
        before = model.weight.grad.clone()
        apply_bin_distance_gradients_(model, bits=4, strength=0.0)
        self.assertTrue(torch.equal(model.weight.grad, before))

    def test_symmetric_quantization_rejects_invalid_bits(self):
        with self.assertRaises(ValueError):
            symmetric_fake_quantize(torch.ones(2), bits=1)

    def test_local_qad_retrains_fake_quantized_student(self):
        loader = DataLoader(TensorDataset(
            torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]]),
            torch.tensor([0, 1, 0, 1])), batch_size=2)
        initial = torch.nn.Linear(2, 2)
        global_state = {name: value.detach().clone()
                        for name, value in initial.state_dict().items()}
        student = torch.nn.Linear(2, 2)
        config = {
            "enabled": True, "mu": 0.01, "alpha": 0.0,
            "temperature": 3.0, "local_epochs": 1,
        }
        updated, _ = local_training(
            student, global_state, 0, loader, loader, learning_rate=0.05,
            round_num=1, astra_config=config, local_objective="qad",
            fake_quant_bits=4, qad_beta=1.0, qad_temperature=1.0,
            qad_ce_weight=1.0)
        self.assertFalse(torch.equal(updated["weight"], global_state["weight"]))
        self.assertTrue(torch.isfinite(updated["weight"]).all())


if __name__ == "__main__":
    unittest.main()
