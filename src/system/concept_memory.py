"""Memória de Conceitos para Recuperação de Concept Drift Recorrente (sem oráculo).

Implementa:
1. Banco de até ``K`` adaptadores de conceito no servidor (``ConceptMemoryManager``).
2. Sondagem guiada apenas pelos dados de treino locais dos clientes selecionados
   (``evaluate_concept_probe``), sem jamais tocar em dados ou rótulos de teste nem
   no cronograma do drift.
3. Combinação ponderada pelos dados ``w_k = softmax(-loss_k / tau)`` com fusão em
   espaço de operador via QR+SVD para pares LoRA ``(lora_A, lora_B)``, eliminando
   termos cruzados bilineares ``B_0 A_1 + B_1 A_0``.
4. Proteção automática das âncoras limpas durante janelas de transição ruidosa e
   alocação de novo slot quando nenhum conceito armazenado explica os dados atuais.
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from utils.fl_math import dequantization, quantization, resize_model_to_pruned

logger = logging.getLogger(__name__)

REGIME_CODES = {"clean": 0, "spawn": 1, "transition": 2}


def clone_state_cpu(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Clona um state_dict para tensores float32 desconectados na CPU."""
    out: dict[str, Any] = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().cpu().float().clone()
        else:
            out[k] = v
    return out


def _is_classifier_head_key(key: str) -> bool:
    """Identifica parâmetros da cabeça linear final de classificação."""
    return (
        key.startswith("classifier.")
        or key.startswith("fc.")
        or ".classifier." in key
        or key in ("fc.weight", "fc.bias", "9.weight", "9.bias")
    )


def _find_lora_pairs(keys: list[str]) -> tuple[list[tuple[str, str]], set[str]]:
    """Localiza pares (key_A, key_B) de matrizes LoRA para fusão no espaço de operador."""
    key_set = set(keys)
    pairs: list[tuple[str, str]] = []
    paired_keys: set[str] = set()
    for k in keys:
        if ".lora_A" in k:
            kb = k.replace(".lora_A", ".lora_B", 1)
            if kb in key_set:
                pairs.append((k, kb))
                paired_keys.add(k)
                paired_keys.add(kb)
    return pairs, paired_keys


def _svd_merge_lora_pair(
    a_tensors: list[torch.Tensor],
    b_tensors: list[torch.Tensor],
    weights: list[float],
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Funde exatamente sum_k w_k (B_k @ A_k) de volta ao rank r via QR + SVD enxuto."""
    r, d_in = a_tensors[0].shape
    d_out, r_b = b_tensors[0].shape
    if r != r_b:
        return None
    for a, b in zip(a_tensors, b_tensors):
        if a.shape != (r, d_in) or b.shape != (d_out, r):
            return None

    active = [(a.detach().cpu().float(), b.detach().cpu().float(), float(w))
              for a, b, w in zip(a_tensors, b_tensors, weights) if w > 1e-6]
    if not active:
        return a_tensors[0].detach().cpu().float().clone(), b_tensors[0].detach().cpu().float().clone()
    if len(active) == 1:
        a0, b0, w0 = active[0]
        scale = math.sqrt(w0)
        return (a0 * scale).clone(), (b0 * scale).clone()

    b_cat = torch.cat([b * w for _, b, w in active], dim=1)   # [d_out, m*r]
    a_cat = torch.cat([a for a, _, _ in active], dim=0)       # [m*r, d_in]

    qb, rb = torch.linalg.qr(b_cat, mode="reduced")           # qb: [d_out, k_eff], rb: [k_eff, m*r]
    qa, ra = torch.linalg.qr(a_cat.T, mode="reduced")         # qa: [d_in, k_eff],  ra: [k_eff, m*r]
    core = rb @ ra.T                                          # [k_eff, k_eff] (ex.: 16x16)
    u, s, vh = torch.linalg.svd(core, full_matrices=False)

    keep = min(r, s.shape[0])
    sqrt_s = torch.sqrt(torch.clamp(s[:keep], min=0.0))
    b_merged = (qb @ u[:, :keep]) * sqrt_s.unsqueeze(0)       # [d_out, keep]
    a_merged = (sqrt_s.unsqueeze(1) * vh[:keep, :]) @ qa.T    # [keep, d_in]

    if keep < r:
        b_pad = torch.zeros((d_out, r), dtype=torch.float32)
        a_pad = torch.zeros((r, d_in), dtype=torch.float32)
        b_pad[:, :keep] = b_merged
        a_pad[:keep, :] = a_merged
        return a_pad, b_pad
    return a_merged, b_merged


def merge_adapter_states(
    states: list[dict[str, Any]],
    weights: list[float],
    target_template: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combina múltiplos state_dicts com pesos ``weights`` (soma = 1).

    Para pares LoRA ``(lora_A, lora_B)``, realiza fusão exata no espaço de operador
    via QR+SVD de rank ``r``; para os demais parâmetros (ex.: ``classifier``), aplica
    combinação convexa direta.
    """
    if not states:
        raise ValueError("states não pode ser vazio")

    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr = np.maximum(w_arr, 0.0)
    total = float(w_arr.sum())
    if total <= 0.0:
        w_arr = np.full(len(states), 1.0 / len(states), dtype=np.float64)
    else:
        w_arr = w_arr / total
    w_list = w_arr.tolist()

    dom_idx = int(np.argmax(w_arr))
    merged: dict[str, Any] = {}
    ref_template = target_template if target_template is not None else states[dom_idx]

    if len(states) == 1 or w_arr[dom_idx] >= 0.999:
        src = states[dom_idx]
        for k, v in src.items():
            if isinstance(v, torch.Tensor):
                tmpl = ref_template.get(k, v)
                if isinstance(tmpl, torch.Tensor):
                    merged[k] = v.detach().to(device=tmpl.device, dtype=tmpl.dtype).clone()
                else:
                    merged[k] = v.detach().clone()
            else:
                merged[k] = v
        return merged

    all_keys = list(states[dom_idx].keys())
    lora_pairs, paired_keys = _find_lora_pairs(all_keys)

    for key_a, key_b in lora_pairs:
        if all(key_a in st and key_b in st and isinstance(st[key_a], torch.Tensor) and isinstance(st[key_b], torch.Tensor)
               for st in states):
            res = _svd_merge_lora_pair(
                [st[key_a] for st in states],
                [st[key_b] for st in states],
                w_list,
            )
            if res is not None:
                a_m, b_m = res
                ta = ref_template.get(key_a, states[dom_idx][key_a])
                tb = ref_template.get(key_b, states[dom_idx][key_b])
                merged[key_a] = a_m.to(device=ta.device, dtype=ta.dtype) if isinstance(ta, torch.Tensor) else a_m
                merged[key_b] = b_m.to(device=tb.device, dtype=tb.dtype) if isinstance(tb, torch.Tensor) else b_m
                continue
        paired_keys.discard(key_a)
        paired_keys.discard(key_b)

    for k in all_keys:
        if k in paired_keys:
            continue
        v0 = states[dom_idx][k]
        if not isinstance(v0, torch.Tensor):
            merged[k] = v0
            continue
        acc: torch.Tensor | None = None
        w_used = 0.0
        for st, w in zip(states, w_list):
            if w <= 0.0 or k not in st or not isinstance(st[k], torch.Tensor):
                continue
            t = st[k].detach().cpu().float()
            if t.shape != v0.shape:
                continue
            acc = t * w if acc is None else acc + t * w
            w_used += w
        if acc is None or w_used <= 0.0:
            acc = v0.detach().cpu().float().clone()
        elif abs(w_used - 1.0) > 1e-6:
            acc = acc / w_used
        tmpl = ref_template.get(k, v0)
        merged[k] = acc.to(device=tmpl.device, dtype=tmpl.dtype) if isinstance(tmpl, torch.Tensor) else acc

    return merged


def softmax_weights_from_losses(losses: list[float], tau: float) -> list[float]:
    """Calcula ``w_k = exp(-loss_k / tau) / sum_j exp(-loss_j / tau)`` de forma estável."""
    if not losses:
        return []
    eff_tau = max(float(tau), 1e-4)
    arr = np.asarray(losses, dtype=np.float64)
    scaled = -(arr - np.min(arr)) / eff_tau
    scaled = np.clip(scaled, -60.0, 0.0)
    exps = np.exp(scaled)
    exps /= np.sum(exps)
    return exps.tolist()


@dataclass
class ConceptSlot:
    slot_id: int
    state: dict[str, Any]
    version: int = 0
    ref_loss: float | None = None
    age: int = 0
    last_used_round: int = 0


class ConceptProbeLatch:
    """Sincroniza respostas de sondagem das threads selecionadas na rodada sem risco de deadlock."""

    def __init__(self, expected: int, resolve_fn):
        self.expected = max(int(expected), 1)
        self.remaining = self.expected
        self.results: dict[int, dict[str, Any]] = {}
        self.resolved = False
        self.resolve_fn = resolve_fn
        self.cond = threading.Condition()

    def submit_and_wait(self, client_id: int, reply: dict[str, Any] | None, timeout: float = 180.0):
        with self.cond:
            if reply is not None and isinstance(reply, dict):
                self.results[client_id] = reply
            self.remaining -= 1
            if self.remaining <= 0 and not self.resolved:
                self.resolved = True
                try:
                    self.resolve_fn(self.results)
                finally:
                    self.cond.notify_all()
                return
            self.cond.wait(timeout=timeout)
            if not self.resolved:
                self.resolved = True
                try:
                    self.resolve_fn(self.results)
                finally:
                    self.cond.notify_all()

    def abort_one(self):
        self.submit_and_wait(-1, None, timeout=0.1)


class ConceptMemoryManager:
    """Gerencia o banco de conceitos recorrentes no servidor."""

    def __init__(
        self,
        max_slots: int,
        num_classes: int,
        initial_state: dict[str, Any],
        detect_threshold: float = 0.50,
        tau: float = 0.50,
        spawn_loss_ratio: float = 0.88,
    ):
        if max_slots < 1:
            raise ValueError("max_slots deve ser >= 1")
        self.max_slots = int(max_slots)
        self.num_classes = max(int(num_classes), 2)
        self.detect_threshold = float(detect_threshold)
        self.tau = float(tau)
        self.spawn_loss_ratio = float(spawn_loss_ratio)
        self.spawn_loss_threshold = self.spawn_loss_ratio * math.log(self.num_classes)

        self.initial_state = clone_state_cpu(initial_state)
        self.trainable_keys = list(self.initial_state.keys())
        self.slots: list[ConceptSlot] = [
            ConceptSlot(slot_id=0, state=clone_state_cpu(initial_state), version=0, ref_loss=None, age=0, last_used_round=0)
        ]
        self.client_known_versions: dict[int, dict[int, int]] = {}

        # Séries diagnósticas salvas em server_*.h5
        self.history_active_slot: list[int] = []
        self.history_num_slots: list[int] = []
        self.history_regime_code: list[int] = []
        self.history_damping_gamma: list[float] = []
        self.history_min_probe_loss: list[float] = []

    def _spawn_state_from(self, donor_state: dict[str, Any]) -> dict[str, Any]:
        """Cria estado inicial para um novo conceito preservando o extrator visual e zerando vieses da cabeça."""
        new_state = clone_state_cpu(donor_state)
        for k, v in self.initial_state.items():
            if _is_classifier_head_key(k) and isinstance(v, torch.Tensor):
                new_state[k] = v.detach().cpu().float().clone()
        return new_state

    def build_probe_packet_for_client(
        self,
        client_id: int,
        probe_samples: int = 128,
        quantize: bool = True,
    ) -> tuple[dict[str, Any], dict[int, int]]:
        """Monta pacote de sondagem para ``client_id`` enviando apenas slots atualizados."""
        if len(self.slots) == 1 and self.slots[0].age == 0:
            return {"__concept_probe__": True, "slots": [], "probe_samples": probe_samples}, {}

        known = self.client_known_versions.get(client_id, {})
        entries = []
        sent_versions: dict[int, int] = {}
        for slot in self.slots:
            sent_versions[slot.slot_id] = slot.version
            if known.get(slot.slot_id) == slot.version:
                entries.append({"slot_id": slot.slot_id, "version": slot.version, "cached": True})
            else:
                payload = quantization(slot.state) if quantize else slot.state
                entries.append({"slot_id": slot.slot_id, "version": slot.version, "cached": False, "state": payload})
        return {"__concept_probe__": True, "slots": entries, "probe_samples": probe_samples}, sent_versions

    def mark_client_versions_received(self, client_id: int, sent_versions: dict[int, int]):
        if not sent_versions:
            return
        cur = self.client_known_versions.setdefault(client_id, {})
        cur.update(sent_versions)

    def aggregate_probe_replies(self, replies: dict[int, dict[str, Any]]) -> tuple[list[float], list[float]]:
        """Agrega perdas e acurácias de sondagem ponderadas pelo número de amostras locais."""
        m = len(self.slots)
        valid = [r for k, r in replies.items()
                 if k >= 0 and isinstance(r, dict) and len(r.get("losses", ())) == m]
        if not valid:
            return [], []
        total_n = sum(max(int(r.get("n", 1)), 1) for r in valid)
        avg_losses = [0.0] * m
        avg_accs = [0.0] * m
        for r in valid:
            w = max(int(r.get("n", 1)), 1) / total_n
            for idx in range(m):
                avg_losses[idx] += w * float(r["losses"][idx])
                if len(r.get("accs", ())) == m:
                    avg_accs[idx] += w * float(r["accs"][idx])
        return avg_losses, avg_accs

    def prepare_round(
        self,
        round_num: int,
        avg_losses: list[float],
        avg_accs: list[float] | None = None,
        template_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Decide regime ('clean', 'spawn', 'transition') e constrói o modelo inicial da rodada."""
        if not avg_losses or (len(self.slots) == 1 and self.slots[0].age == 0):
            start_state = merge_adapter_states([self.slots[0].state], [1.0], target_template=template_state)
            logger.info(
                f"[CONCEPT MEMORY] Round {round_num}: Bootstrap inicial no Slot 0 (slots=1/{self.max_slots})"
            )
            return {
                "regime": "clean",
                "active_slot": 0,
                "weights": [1.0],
                "start_state": start_state,
                "damping_gamma": 0.0,
                "probe_losses": [],
                "min_probe_loss": float("nan"),
            }

        best_idx = int(np.argmin(avg_losses))
        min_loss = float(avg_losses[best_idx])
        best_slot = self.slots[best_idx]
        loss_str = ", ".join(
            f"S{s.slot_id}:{l:.3f}(ref={'-' if s.ref_loss is None else f'{s.ref_loss:.2f}'})"
            for s, l in zip(self.slots, avg_losses)
        )

        is_clean = (
            best_slot.age == 0
            or (best_slot.ref_loss is None and min_loss <= self.spawn_loss_threshold)
            or (best_slot.ref_loss is not None and min_loss <= best_slot.ref_loss + self.detect_threshold)
        )

        if is_clean:
            old_ref = best_slot.ref_loss
            if best_slot.ref_loss is None:
                best_slot.ref_loss = min_loss
            elif min_loss < best_slot.ref_loss:
                best_slot.ref_loss = 0.20 * best_slot.ref_loss + 0.80 * min_loss
            else:
                best_slot.ref_loss = 0.85 * best_slot.ref_loss + 0.15 * min_loss

            weights = softmax_weights_from_losses(avg_losses, self.tau)
            start_state = merge_adapter_states([s.state for s in self.slots], weights, target_template=template_state)
            logger.info(
                f"[CONCEPT MEMORY] Round {round_num}: CLEAN -> Slot {best_slot.slot_id} "
                f"(loss={min_loss:.3f}, ref={'-' if old_ref is None else f'{old_ref:.2f}'}->{best_slot.ref_loss:.2f}, "
                f"w={[round(w, 3) for w in weights]} | probes=[{loss_str}])"
            )
            return {
                "regime": "clean",
                "active_slot": best_idx,
                "weights": weights,
                "start_state": start_state,
                "damping_gamma": 0.0,
                "probe_losses": avg_losses,
                "min_probe_loss": min_loss,
            }

        if min_loss > self.spawn_loss_threshold:
            spawned_state = self._spawn_state_from(best_slot.state)
            if len(self.slots) < self.max_slots:
                new_slot_id = len(self.slots)
                new_slot = ConceptSlot(
                    slot_id=new_slot_id,
                    state=spawned_state,
                    version=0,
                    ref_loss=None,
                    age=0,
                    last_used_round=round_num,
                )
                self.slots.append(new_slot)
                target_idx = len(self.slots) - 1
                action_desc = f"novo Slot {new_slot_id} criado ({len(self.slots)}/{self.max_slots})"
            else:
                candidates = [i for i in range(len(self.slots)) if i != best_idx] or [0]
                target_idx = min(candidates, key=lambda i: self.slots[i].last_used_round)
                replaced_slot = self.slots[target_idx]
                replaced_slot.state = spawned_state
                replaced_slot.version += 1
                replaced_slot.ref_loss = None
                replaced_slot.age = 0
                replaced_slot.last_used_round = round_num
                action_desc = f"Slot {replaced_slot.slot_id} reciclado (LRU)"

            weights = [1.0 if i == target_idx else 0.0 for i in range(len(self.slots))]
            start_state = merge_adapter_states([self.slots[target_idx].state], [1.0], target_template=template_state)
            logger.info(
                f"[CONCEPT MEMORY] Round {round_num}: SPAWN -> {action_desc} "
                f"(min_loss={min_loss:.3f} > spawn_thr={self.spawn_loss_threshold:.2f} | probes=[{loss_str}])"
            )
            return {
                "regime": "spawn",
                "active_slot": target_idx,
                "weights": weights,
                "start_state": start_state,
                "damping_gamma": 0.0,
                "probe_losses": avg_losses,
                "min_probe_loss": min_loss,
            }

        # Regime 'transition': mistura gradual ou ruído moderado detectado
        weights = softmax_weights_from_losses(avg_losses, self.tau)
        start_state = merge_adapter_states([s.state for s in self.slots], weights, target_template=template_state)
        ref_val = best_slot.ref_loss if best_slot.ref_loss is not None else min_loss
        thr_low = ref_val + self.detect_threshold
        denom = max(self.spawn_loss_threshold - thr_low, 0.50)
        ratio = max(0.0, min(1.0, (min_loss - thr_low) / denom))
        damping_gamma = float(0.25 + 0.40 * ratio)  # em [0.25, 0.65]
        logger.info(
            f"[CONCEPT MEMORY] Round {round_num}: TRANSITION -> protegendo slots limpos | "
            f"dom=S{best_slot.slot_id}, loss={min_loss:.3f} > thr={thr_low:.2f}, "
            f"w={[round(w, 3) for w in weights]}, gamma={damping_gamma:.2f} | probes=[{loss_str}]"
        )
        return {
            "regime": "transition",
            "active_slot": best_idx,
            "weights": weights,
            "start_state": start_state,
            "damping_gamma": damping_gamma,
            "probe_losses": avg_losses,
            "min_probe_loss": min_loss,
        }

    def finalize_round(
        self,
        round_num: int,
        aggregated_state: dict[str, Any],
        decision: dict[str, Any],
    ) -> dict[str, Any]:
        """Atualiza o slot ativo (se limpo/spawn) ou amortece o modelo transitório sem sujar a memória."""
        regime = decision["regime"]
        active_idx = int(decision["active_slot"])
        gamma = float(decision.get("damping_gamma", 0.0))
        min_loss = float(decision.get("min_probe_loss", float("nan")))

        trainable_agg = {k: aggregated_state[k] for k in self.trainable_keys if k in aggregated_state}
        if not trainable_agg:
            trainable_agg = aggregated_state

        if regime in ("clean", "spawn"):
            slot = self.slots[active_idx]
            slot.state = clone_state_cpu(trainable_agg)
            slot.version += 1
            slot.age += 1
            slot.last_used_round = round_num
            final_state = aggregated_state
        else:
            self.slots[active_idx].last_used_round = round_num
            merged_trainable = merge_adapter_states(
                [decision["start_state"], trainable_agg],
                [gamma, 1.0 - gamma],
                target_template=trainable_agg,
            )
            final_state = aggregated_state.copy()
            final_state.update(merged_trainable)

        self.history_active_slot.append(self.slots[active_idx].slot_id)
        self.history_num_slots.append(len(self.slots))
        self.history_regime_code.append(REGIME_CODES.get(regime, 0))
        self.history_damping_gamma.append(gamma)
        self.history_min_probe_loss.append(0.0 if math.isnan(min_loss) else min_loss)
        return final_state


def evaluate_concept_probe(
    model: nn.Module,
    probe_packet: dict[str, Any],
    train_loader,
    slot_cache: dict[int, tuple[int, dict[str, Any]]],
    batch_size: int = 32,
) -> dict[str, Any]:
    """Avalia os slots da memória exclusivamente sobre uma amostra determinística de TREINO local."""
    entries = probe_packet.get("slots", [])
    max_samples = int(probe_packet.get("probe_samples", 128))
    ds = train_loader.dataset
    n_total = len(ds)
    n_eval = min(n_total, max_samples)

    if not entries or n_eval == 0:
        return {"losses": [], "accs": [], "n": n_eval}

    # Atualiza cache local do cliente e resolve state_dicts na CPU
    resolved_states: list[dict[str, Any]] = []
    for item in entries:
        sid = int(item["slot_id"])
        ver = int(item["version"])
        if item.get("cached"):
            cached_entry = slot_cache.get(sid)
            if cached_entry is None or cached_entry[0] != ver:
                raise RuntimeError(f"Slot {sid}@v{ver} marcado como cached mas ausente no cliente")
            resolved_states.append(cached_entry[1])
        else:
            raw_state = item["state"]
            if raw_state and not isinstance(next(iter(raw_state.values())), torch.Tensor):
                raw_state = dequantization(raw_state)
            cpu_state = clone_state_cpu(raw_state)
            slot_cache[sid] = (ver, cpu_state)
            resolved_states.append(cpu_state)

    # Pré-materializa os mini-batches de treino UMA única vez para comparar todos os slots nos mesmos exemplos
    indices = np.linspace(0, n_total - 1, num=n_eval, dtype=int)
    samples = [ds[int(idx)] for idx in indices]
    batches: list[tuple[Any, torch.Tensor]] = []
    collate = getattr(train_loader, "collate_fn", None)
    for start in range(0, n_eval, batch_size):
        chunk = samples[start:start + batch_size]
        if collate is not None:
            bx, by = collate(chunk)
        else:
            xs, ys = zip(*chunk)
            bx = torch.stack([x if isinstance(x, torch.Tensor) else torch.as_tensor(x) for x in xs])
            by = torch.tensor([int(y) for y in ys], dtype=torch.long)
        batches.append((bx, by))

    device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype
    saved_trainable = {n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad}

    losses: list[float] = []
    accs: list[float] = []
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    autocast_dtype = (
        model_dtype if model_dtype in (torch.float16, torch.bfloat16)
        else (torch.float16 if device.type == "cuda" else torch.bfloat16)
    )
    use_autocast = device.type in ("cuda", "cpu")

    try:
        with torch.no_grad():
            gpu_batches = []
            for bx, by in batches:
                by_dev = by.to(device).view(-1)
                if isinstance(bx, torch.Tensor):
                    bx_dev = bx.to(device, dtype=model_dtype) if bx.is_floating_point() else bx.to(device)
                else:
                    bx_dev = {
                        k: (v.to(device, dtype=model_dtype) if getattr(v, "is_floating_point", lambda: False)() else v.to(device))
                        for k, v in bx.items()
                    }
                gpu_batches.append((bx_dev, by_dev))

            for st in resolved_states:
                resize_model_to_pruned(model, st)
                model.eval()
                total_loss = 0.0
                correct = 0
                count = 0
                for bx_dev, by_dev in gpu_batches:
                    if use_autocast and device.type == "cuda":
                        with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                            out = model(**bx_dev) if not isinstance(bx_dev, torch.Tensor) else model(bx_dev)
                    else:
                        out = model(**bx_dev) if not isinstance(bx_dev, torch.Tensor) else model(bx_dev)
                    logits = out.get("logits", out) if isinstance(out, dict) else out
                    total_loss += float(loss_fn(logits.float(), by_dev).item())
                    preds = torch.argmax(logits, dim=1)
                    correct += int((preds == by_dev).sum().item())
                    count += int(by_dev.numel())
                losses.append(total_loss / max(count, 1))
                accs.append(100.0 * correct / max(count, 1))
            del gpu_batches
    finally:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in saved_trainable and p.data.shape == saved_trainable[n].shape:
                    p.data.copy_(saved_trainable[n])
        del saved_trainable

    return {"losses": losses, "accs": accs, "n": n_eval}
