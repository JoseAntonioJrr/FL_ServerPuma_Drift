"""Testes unitários para o módulo ConceptMemoryManager e fusão LoRA QR+SVD."""

import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "src" / "system"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from concept_memory import (
    ConceptMemoryManager,
    ConceptProbeLatch,
    evaluate_concept_probe,
    merge_adapter_states,
    softmax_weights_from_losses,
)


class _ToyLoRAModel(nn.Module):
    def __init__(self, d_in=16, r=4, num_classes=10):
        super().__init__()
        self.lora_a = nn.Parameter(torch.randn(r, d_in) * 0.1)
        self.lora_b = nn.Parameter(torch.zeros(d_in, r))
        self.classifier = nn.Linear(d_in, num_classes)

    def forward(self, x):
        h = x + (x @ self.lora_a.T) @ self.lora_b.T
        return self.classifier(h)


class ConceptMemoryUnitTests(unittest.TestCase):
    def test_svd_merge_eliminates_rotated_lora_crossterms(self):
        torch.manual_seed(0)
        # Dois adaptadores de rank efetivo 2 em r=4 com rotação ortogonal arbitrária Q
        a0 = torch.zeros(4, 12)
        b0 = torch.zeros(10, 4)
        a0[:2] = torch.randn(2, 12)
        b0[:, :2] = torch.randn(10, 2)

        a1 = torch.zeros(4, 12)
        b1 = torch.zeros(10, 4)
        a1[:2] = torch.randn(2, 12)
        b1[:, :2] = torch.randn(10, 2)
        # Rotaciona a base interna de (b1, a1) por matriz ortogonal Q: B1' @ A1' == B1 @ A1
        q, _ = torch.linalg.qr(torch.randn(4, 4))
        b1_rot = b1 @ q
        a1_rot = q.T @ a1

        s0 = {"enc.lora_A.default.weight": a0, "enc.lora_B.default.weight": b0, "classifier.weight": torch.ones(5, 12)}
        s1 = {"enc.lora_A.default.weight": a1_rot, "enc.lora_B.default.weight": b1_rot, "classifier.weight": 3.0 * torch.ones(5, 12)}

        merged = merge_adapter_states([s0, s1], [0.5, 0.5])
        dw_exact = 0.5 * (b0 @ a0) + 0.5 * (b1_rot @ a1_rot)
        dw_merged = merged["enc.lora_B.default.weight"] @ merged["enc.lora_A.default.weight"]
        # Como rank(dw_exact) <= 4 = r, a reconstrução QR+SVD deve ser exata!
        self.assertTrue(torch.allclose(dw_merged, dw_exact, atol=1e-5))
        self.assertTrue(torch.allclose(merged["classifier.weight"], 2.0 * torch.ones(5, 12)))

    def test_lifecycle_clean_spawn_transition_and_recall(self):
        init_sd = {
            "vision.lora_A.default.weight": torch.zeros(4, 8),
            "vision.lora_B.default.weight": torch.zeros(8, 4),
            "classifier.weight": torch.zeros(100, 8),
            "classifier.bias": torch.zeros(100),
        }
        cm = ConceptMemoryManager(max_slots=4, num_classes=100, initial_state=init_sd, detect_threshold=0.50, tau=0.50)

        # Round 1: bootstrap no Slot 0
        d1 = cm.prepare_round(1, [])
        self.assertEqual(d1["regime"], "clean")
        self.assertEqual(d1["active_slot"], 0)
        c1_state = {k: v + 1.0 for k, v in init_sd.items()}
        cm.finalize_round(1, c1_state, d1)
        self.assertEqual(cm.slots[0].age, 1)

        # Rounds 2..4: convergência limpa no Conceito 1 (loss cai 3.2 -> 1.8)
        for r, loss_val in [(2, 3.2), (3, 2.2), (4, 1.8)]:
            dr = cm.prepare_round(r, [loss_val])
            self.assertEqual(dr["regime"], "clean")
            self.assertEqual(dr["active_slot"], 0)
            cm.finalize_round(r, {k: v + float(r) for k, v in init_sd.items()}, dr)

        saved_slot0_head = cm.slots[0].state["classifier.weight"].clone()

        # Round 5 (Abrupto): loss salta para 5.9 (> spawn_loss_threshold ~ 4.05) -> SPAWN Slot 1!
        d5 = cm.prepare_round(5, [5.9])
        self.assertEqual(d5["regime"], "spawn")
        self.assertEqual(d5["active_slot"], 1)
        self.assertEqual(len(cm.slots), 2)
        # Cabeça do novo slot foi resetada para neutro, mas extrator visual veio do doador!
        self.assertTrue(torch.allclose(d5["start_state"]["classifier.weight"], torch.zeros(100, 8)))
        self.assertTrue(torch.allclose(d5["start_state"]["vision.lora_A.default.weight"], cm.slots[0].state["vision.lora_A.default.weight"]))
        c2_state = {k: v - 2.0 for k, v in init_sd.items()}
        cm.finalize_round(5, c2_state, d5)
        # Slot 0 permaneceu 100% intacto!
        self.assertTrue(torch.allclose(cm.slots[0].state["classifier.weight"], saved_slot0_head))

        # Round 6: Conceito 2 estabiliza no Slot 1
        d6 = cm.prepare_round(6, [5.8, 2.1])
        self.assertEqual(d6["regime"], "clean")
        self.assertEqual(d6["active_slot"], 1)
        cm.finalize_round(6, c2_state, d6)

        # Round 7 (Transição gradual alpha=0.5): ambos os slots com loss intermediária 3.4 -> TRANSITION
        d7 = cm.prepare_round(7, [3.4, 3.5])
        self.assertEqual(d7["regime"], "transition")
        self.assertGreater(d7["damping_gamma"], 0.0)
        noisy_agg = {k: torch.full_like(v, 99.0) for k, v in init_sd.items()}
        out7 = cm.finalize_round(7, noisy_agg, d7)
        # Slots limpos NÃO foram sobrescritos pelo update ruidoso!
        self.assertTrue(torch.allclose(cm.slots[0].state["classifier.weight"], saved_slot0_head))
        self.assertTrue(torch.allclose(cm.slots[1].state["classifier.weight"], c2_state["classifier.weight"]))
        self.assertFalse(torch.allclose(out7["classifier.weight"], noisy_agg["classifier.weight"]))

        # Round 10 (Retorno do Conceito 1): Slot 0 reconhecido instantaneamente!
        d10 = cm.prepare_round(10, [1.75, 5.9])
        self.assertEqual(d10["regime"], "clean")
        self.assertEqual(d10["active_slot"], 0)
        self.assertGreater(d10["weights"][0], 0.999)

    def test_client_probe_and_caching_preserves_model_weights(self):
        torch.manual_seed(42)
        model = _ToyLoRAModel(d_in=8, r=2, num_classes=4)
        orig_weights = {n: p.detach().clone() for n, p in model.named_parameters()}

        X = torch.randn(40, 8)
        y = torch.zeros(40, dtype=torch.long)
        loader = DataLoader(TensorDataset(X, y), batch_size=8, shuffle=True)

        good_sd = {n: p.detach().clone() for n, p in model.named_parameters()}
        good_sd["classifier.bias"] = torch.tensor([10.0, -5.0, -5.0, -5.0])
        bad_sd = {n: p.detach().clone() for n, p in model.named_parameters()}
        bad_sd["classifier.bias"] = torch.tensor([-5.0, 10.0, -5.0, -5.0])

        cm = ConceptMemoryManager(max_slots=3, num_classes=4, initial_state=good_sd)
        cm.slots[0].state = good_sd
        cm.slots[0].age = 1
        cm.slots[0].version = 1
        d_spawn = cm.prepare_round(2, [5.0])  # força segundo slot
        cm.finalize_round(2, bad_sd, d_spawn)

        slot_cache = {}
        pkt1, vers1 = cm.build_probe_packet_for_client(client_id=0, probe_samples=32, quantize=True)
        self.assertFalse(pkt1["slots"][0]["cached"])
        rep1 = evaluate_concept_probe(model, pkt1, loader, slot_cache=slot_cache)
        cm.mark_client_versions_received(0, vers1)

        self.assertEqual(len(rep1["losses"]), 2)
        self.assertLess(rep1["losses"][0], rep1["losses"][1])
        self.assertGreater(rep1["accs"][0], 95.0)
        self.assertLess(rep1["accs"][1], 5.0)

        # Verifica que os pesos originais do cliente foram restaurados intactos
        for n, p in model.named_parameters():
            self.assertTrue(torch.allclose(p, orig_weights[n]))

        # Segunda sondagem sem mudança de versão usa cache local (cached=True)
        pkt2, _ = cm.build_probe_packet_for_client(client_id=0, probe_samples=32, quantize=True)
        self.assertTrue(all(it["cached"] for it in pkt2["slots"]))
        rep2 = evaluate_concept_probe(model, pkt2, loader, slot_cache=slot_cache)
        self.assertEqual(rep1["losses"], rep2["losses"])

    def test_probe_latch_never_deadlocks_on_abort(self):
        resolved_box = []
        latch = ConceptProbeLatch(2, lambda res: resolved_box.append(dict(res)))
        import threading
        t = threading.Thread(target=lambda: latch.submit_and_wait(0, {"losses": [1.0], "n": 10}, timeout=5.0))
        t.start()
        latch.abort_one()
        t.join(timeout=2.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(len(resolved_box), 1)
        self.assertIn(0, resolved_box[0])


if __name__ == "__main__":
    unittest.main()

