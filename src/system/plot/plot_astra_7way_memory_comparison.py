#!/usr/bin/env python3
"""
ASTRA 7-Way Comparative Benchmark & Drift Recovery Diagnostics:
1. Stationary Baseline (FedAvg No Drift)             [Green #2ca02c]
2. FedAvg Periodic Abrupt Drift                      [Red #d62728]
3. FedAvg Periodic Gradual Drift (Start R5)          [Blue #1f77b4]
4. ASTRA-FL Periodic Abrupt Drift                    [Gold #d4ac0d]
5. ASTRA-FL Periodic Gradual Drift (Start R5)        [Purple #7b1fa2]
6. ASTRA-FL + Concept Memory Abrupt Drift            [Teal #0b7285]
7. ASTRA-FL + Concept Memory Gradual Drift (Start R5)[Magenta #c2185b]
"""

import sys
import types
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

_SRC_DIR = Path(__file__).resolve().parent.parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
from utils.drift_schedule import periodic_gradual_alpha_schedule, phase_for_round

plt.rcParams.update({
    "font.size": 11.5,
    "axes.labelsize": 12.5,
    "axes.titlesize": 12.5,
    "legend.fontsize": 9.0,
    "savefig.dpi": 300,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})

RESULTS = _SRC_DIR / "results"
L = 5


def extract_metrics(hf):
    has_official = (
        "rs_test_acc_orig" in hf
        and "rs_test_acc_drift" in hf
        and bool(hf.attrs.get("drift_enabled", False))
    )
    loss_orig = np.array(hf["rs_test_loss_orig"], dtype=float) if "rs_test_loss_orig" in hf else None
    loss_drift = np.array(hf["rs_test_loss_drift"], dtype=float) if "rs_test_loss_drift" in hf else None
    loss_raw = np.array(hf["rs_test_loss"], dtype=float) if "rs_test_loss" in hf else None
    clients_acc = np.array(hf["rs_test_acc_clients"], dtype=float) if "rs_test_acc_clients" in hf else None

    cm_slot = np.array(hf["cm_active_slot"], dtype=int) if "cm_active_slot" in hf else None
    cm_num_slots = np.array(hf["cm_num_slots"], dtype=int) if "cm_num_slots" in hf else None
    cm_regime = np.array(hf["cm_regime_code"], dtype=int) if "cm_regime_code" in hf else None
    cm_gamma = np.array(hf["cm_damping_gamma"], dtype=float) if "cm_damping_gamma" in hf else None

    if has_official:
        g_orig = np.array(hf["rs_test_acc_orig"], dtype=float)
        g_drift = np.array(hf["rs_test_acc_drift"], dtype=float)
        n = min(len(g_orig), len(g_drift))
        is_legacy_pg = (
            str(hf.attrs.get("drift_type", "")) == "gradual"
            and int(hf.attrs.get("drift_freq", L)) > 0
            and int(hf.attrs.get("periodic_gradual_start", 1)) < int(hf.attrs.get("drift_freq", L))
        )
        args = types.SimpleNamespace(
            drift=True,
            drift_type=str(hf.attrs.get("drift_type", "abrupt")),
            drift_round=int(hf.attrs.get("drift_round", 10)),
            drift_length=int(hf.attrs.get("drift_length", 5)),
            drift_freq=int(hf.attrs.get("drift_freq", L)),
            legacy_periodic_gradual=is_legacy_pg,
        )
        g_active = np.empty(n, dtype=float)
        active_loss = np.empty(n, dtype=float) if (loss_orig is not None and loss_drift is not None) else None
        for r in range(1, n + 1):
            st = phase_for_round(r, args, is_drifted_client=True, legacy_gradual_server_hold=False)
            if st.phase == "phase1":
                g_active[r - 1] = g_orig[r - 1]
                if active_loss is not None:
                    active_loss[r - 1] = loss_orig[r - 1]
            elif st.phase == "phase2":
                g_active[r - 1] = g_drift[r - 1]
                if active_loss is not None:
                    active_loss[r - 1] = loss_drift[r - 1]
            else:
                g_active[r - 1] = (1.0 - st.alpha) * g_orig[r - 1] + st.alpha * g_drift[r - 1]
                if active_loss is not None:
                    active_loss[r - 1] = (1.0 - st.alpha) * loss_orig[r - 1] + st.alpha * loss_drift[r - 1]
        return {
            "active_acc": g_active,
            "orig_acc": g_orig[:n],
            "drift_acc": g_drift[:n],
            "clients_acc": clients_acc[:n] if clients_acc is not None else None,
            "active_loss": active_loss if active_loss is not None else (loss_raw[:n] if loss_raw is not None else None),
            "cm_slot": cm_slot[:n] if cm_slot is not None else None,
            "cm_num_slots": cm_num_slots[:n] if cm_num_slots is not None else None,
            "cm_regime": cm_regime[:n] if cm_regime is not None else None,
            "cm_gamma": cm_gamma[:n] if cm_gamma is not None else None,
            "legacy_periodic_gradual": is_legacy_pg,
        }

    acc = np.array(hf["rs_test_acc"], dtype=float)
    n = len(acc)
    return {
        "active_acc": acc,
        "orig_acc": acc,
        "drift_acc": acc,
        "clients_acc": clients_acc[:n] if clients_acc is not None else None,
        "active_loss": loss_raw[:n] if loss_raw is not None else None,
        "cm_slot": cm_slot[:n] if cm_slot is not None else None,
        "cm_num_slots": cm_num_slots[:n] if cm_num_slots is not None else None,
        "cm_regime": cm_regime[:n] if cm_regime is not None else None,
        "cm_gamma": cm_gamma[:n] if cm_gamma is not None else None,
        "legacy_periodic_gradual": False,
    }


def load_exp_data(exp_name: str):
    target_dir = RESULTS / exp_name
    server_files = sorted(target_dir.glob("server_*.h5"))
    if not server_files:
        raise FileNotFoundError(f"Nenhum server_*.h5 encontrado em {target_dir}")
    with h5py.File(server_files[-1], "r") as hf:
        return extract_metrics(hf)


def abrupt_phase(n_rounds, L=5):
    ph, cur = [], 0
    for t in range(1, n_rounds + 1):
        if t % L == 0:
            cur = 1 if (t // L) % 2 == 1 else 0
        ph.append(cur)
    return np.array(ph)


def compute_abrupt_cycle_metrics(acc: np.ndarray, L: int = 5, rec_ratio: float = 0.90):
    """Calcula para cada fronteira de drift r in {5, 10, ..., 50}:
    - queda imediata (acc[r-2] - acc[r-1]), valores positivos = queda; negativos = ganho!
    - rodadas até recuperar >= rec_ratio * acc[r-2] dentro da janela [r..min(r+L-1, N)] (L se não recuperar).
    """
    n = len(acc)
    drift_rounds = list(range(L, n + 1, L))
    drops = []
    rec_rounds = []
    for dr in drift_rounds:
        pre = acc[dr - 2]
        at_shock = acc[dr - 1]
        drops.append(float(pre - at_shock))
        target = rec_ratio * pre
        window_end = min(dr - 1 + L, n)
        recovered_in = L
        for offset, idx in enumerate(range(dr - 1, window_end)):
            if acc[idx] >= target:
                recovered_in = offset  # 0 = recuperou na própria rodada do choque!
                break
        rec_rounds.append(recovered_in)
    return drift_rounds, np.array(drops), np.array(rec_rounds)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="ASTRA 7-Way Concept Memory Comparison Plot")
    parser.add_argument("--nodrift-exp", type=str, default="clip_astra_cifar100_a0.1_e1_nodrift")
    parser.add_argument("--abrupt-fedavg-exp", type=str, default="clip_astra_cifar100_a0.1_e1_abrupt_drift")
    parser.add_argument("--gradual-fedavg-exp", type=str, default="clip_astra_cifar100_a0.1_e1_gradual_r5_drift")
    parser.add_argument("--abrupt-astra-exp", type=str, default="clip_astrafl_cifar100_a0.1_e1_abrupt_drift")
    parser.add_argument("--gradual-astra-exp", type=str, default="clip_astrafl_cifar100_a0.1_e1_gradual_r5_drift")
    parser.add_argument("--abrupt-cm-exp", type=str, default="clip_conceptmem_cifar100_a0.1_e1_abrupt_drift")
    parser.add_argument("--gradual-cm-exp", type=str, default="clip_conceptmem_cifar100_a0.1_e1_gradual_r5_drift")
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else RESULTS / args.nodrift_exp
    out_dir.mkdir(parents=True, exist_ok=True)

    nodrift = load_exp_data(args.nodrift_exp)
    fa_ab = load_exp_data(args.abrupt_fedavg_exp)
    fa_gr = load_exp_data(args.gradual_fedavg_exp)
    as_ab = load_exp_data(args.abrupt_astra_exp)
    as_gr = load_exp_data(args.gradual_astra_exp)
    cm_ab = load_exp_data(args.abrupt_cm_exp)
    cm_gr = load_exp_data(args.gradual_cm_exp)

    all_series = [nodrift, fa_ab, fa_gr, as_ab, as_gr, cm_ab, cm_gr]
    n = min(len(d["active_acc"]) for d in all_series)
    rounds = np.arange(1, n + 1)

    s_acc = nodrift["active_acc"][:n]
    faa_acc = fa_ab["active_acc"][:n]
    fag_acc = fa_gr["active_acc"][:n]
    asa_acc = as_ab["active_acc"][:n]
    asg_acc = as_gr["active_acc"][:n]
    cma_acc = cm_ab["active_acc"][:n]
    cmg_acc = cm_gr["active_acc"][:n]

    alpha = np.array(periodic_gradual_alpha_schedule(n, L=L, legacy=False))
    ceiling = 100.0 * np.maximum(alpha, 1.0 - alpha)
    ph = abrupt_phase(n, L=L)

    # Cores preservadas dos 5 cenários anteriores + 2 novas cores contrastantes
    c_s = "#2ca02c"    # Verde (Estacionário)
    c_faa = "#d62728"  # Vermelho (FedAvg Abrupto)
    c_fag = "#1f77b4"  # Azul (FedAvg Gradual)
    c_asa = "#d4ac0d"  # Amarelo/Ouro (ASTRA-FL Abrupto)
    c_asg = "#7b1fa2"  # Roxo (ASTRA-FL Gradual)
    c_cma = "#0b7285"  # Azul-Petróleo/Teal (ASTRA-FL + Concept Memory Abrupto)
    c_cmg = "#c2185b"  # Magenta/Rubi (ASTRA-FL + Concept Memory Gradual)

    # ==========================================
    # FIGURA 1: Trajetória Completa 7-Way
    # ==========================================
    fig, ax = plt.subplots(figsize=(13.5, 7.2))
    for t in range(n):
        if ph[t] == 1:
            ax.axvspan(t + 0.5, t + 1.5, color="#ff7f0e", alpha=0.06, lw=0)
    for dr in range(L, n + 1, L):
        ax.axvline(dr, color="gray", linestyle=":", linewidth=1.0, alpha=0.6)

    ax.plot(rounds, s_acc, color=c_s, lw=2.6, marker="^", ms=4.5,
            label=f"Stationary Baseline (No Drift) — Peak: {s_acc.max():.1f}%, Mean: {s_acc.mean():.1f}%")
    ax.plot(rounds, faa_acc, color=c_faa, lw=1.7, ls="--", marker="s", ms=3.5, alpha=0.80,
            label=f"FedAvg Abrupt — Peak: {faa_acc.max():.1f}%, Mean: {faa_acc.mean():.1f}%")
    ax.plot(rounds, asa_acc, color=c_asa, lw=2.0, ls="-.", marker="D", ms=3.8, markeredgecolor="#8d6e10", alpha=0.90,
            label=f"ASTRA-FL Abrupt — Peak: {asa_acc.max():.1f}%, Mean: {asa_acc.mean():.1f}%")
    ax.plot(rounds, cma_acc, color=c_cma, lw=2.9, marker="*", ms=6.5,
            label=f"ASTRA-FL + Concept Memory Abrupt — Peak: {cma_acc.max():.1f}%, Mean: {cma_acc.mean():.1f}%")

    ax.plot(rounds, fag_acc, color=c_fag, lw=1.7, ls="--", marker="o", ms=3.5, alpha=0.80,
            label=f"FedAvg Gradual (R5) — Peak: {fag_acc.max():.1f}%, Mean: {fag_acc.mean():.1f}%")
    ax.plot(rounds, asg_acc, color=c_asg, lw=2.0, ls="-.", marker="P", ms=4.2, alpha=0.90,
            label=f"ASTRA-FL Gradual (R5) — Peak: {asg_acc.max():.1f}%, Mean: {asg_acc.mean():.1f}%")
    ax.plot(rounds, cmg_acc, color=c_cmg, lw=2.9, marker="X", ms=5.0,
            label=f"ASTRA-FL + Concept Memory Gradual (R5) — Peak: {cmg_acc.max():.1f}%, Mean: {cmg_acc.mean():.1f}%")

    ax.plot(rounds, ceiling, color="#666666", ls=":", lw=1.5, alpha=0.8,
            label=r"Gradual Bayes Ceiling $\max(\alpha, 1-\alpha)$")
    ax.plot([], [], color="#ff7f0e", alpha=0.22, lw=8, label="Phase 2 active window (Abrupt)")

    ax.set_title(
        "LoRA-CLIP on CIFAR-100 (ASTRA α=0.1, E=1, 20 Clients, Zero Leakage — Drift Starting at Round 5)\n"
        "7-Way Benchmark: Stationary vs. FedAvg vs. ASTRA-FL vs. ASTRA-FL + Concept Memory (Recurrent Recovery)",
        fontweight="bold", fontsize=12.5,
    )
    ax.set_xlabel("Communication Round", fontweight="bold")
    ax.set_ylabel("Global Test Accuracy (%) — Official 10k Active Concept", fontweight="bold")
    ax.set_xlim(1, n)
    ax.set_ylim(0, 105)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(10))
    ax.grid(True)
    ax.legend(loc="lower right", ncol=2, framealpha=0.94, edgecolor="#cccccc", fontsize=8.6)

    fig.tight_layout()
    p1 = out_dir / "08_astra_7way_memory_comparison.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Salvo: {p1}")

    # ==========================================
    # FIGURA 2: Multi-Painel Separando Abrupto, Gradual R5 e Loss Ativa
    # ==========================================
    fig, axes = plt.subplots(3, 1, figsize=(13.0, 13.8), sharex=True)

    # Painel A: Abrupto
    ax_a = axes[0]
    for t in range(n):
        if ph[t] == 1:
            ax_a.axvspan(t + 0.5, t + 1.5, color="#ff7f0e", alpha=0.07, lw=0)
    for dr in range(L, n + 1, L):
        ax_a.axvline(dr, color="gray", ls=":", lw=1.0, alpha=0.6)
    ax_a.plot(rounds, s_acc, color=c_s, lw=2.3, marker="^", ms=3.8, label=f"Stationary ({s_acc.mean():.1f}%)")
    ax_a.plot(rounds, faa_acc, color=c_faa, lw=1.8, ls="--", marker="s", ms=3.5, label=f"FedAvg Abrupt ({faa_acc.mean():.1f}%)")
    ax_a.plot(rounds, asa_acc, color=c_asa, lw=2.0, marker="D", ms=3.8, markeredgecolor="#8d6e10", label=f"ASTRA-FL Abrupt ({asa_acc.mean():.1f}%)")
    ax_a.plot(rounds, cma_acc, color=c_cma, lw=2.8, marker="*", ms=6.0, label=f"ASTRA-FL + Concept Memory Abrupt ({cma_acc.mean():.1f}%)")
    ax_a.set_ylabel("Accuracy (%)", fontweight="bold")
    ax_a.set_ylim(0, 105)
    ax_a.yaxis.set_major_locator(ticker.MultipleLocator(20))
    ax_a.grid(True)
    ax_a.legend(loc="lower right", ncol=2, framealpha=0.93)
    ax_a.set_title("A) Periodic Abrupt Drift (L=5, First Drift at Round 5) — Active-Concept Global Accuracy", fontweight="bold")

    # Painel B: Gradual (R5)
    ax_b = axes[1]
    for dr in range(L, n + 1, L):
        ax_b.axvline(dr, color="gray", ls=":", lw=1.0, alpha=0.6)
    ax_b.plot(rounds, s_acc, color=c_s, lw=2.1, marker="^", ms=3.5, alpha=0.85, label=f"Stationary ({s_acc.mean():.1f}%)")
    ax_b.plot(rounds, ceiling, color="#555555", ls=":", lw=1.6, label=f"Bayes Ceiling ({ceiling.mean():.1f}%)")
    ax_b.plot(rounds, fag_acc, color=c_fag, lw=1.8, ls="--", marker="o", ms=3.5, label=f"FedAvg Gradual R5 ({fag_acc.mean():.1f}%)")
    ax_b.plot(rounds, asg_acc, color=c_asg, lw=2.0, marker="P", ms=4.0, label=f"ASTRA-FL Gradual R5 ({asg_acc.mean():.1f}%)")
    ax_b.plot(rounds, cmg_acc, color=c_cmg, lw=2.8, marker="X", ms=4.8, label=f"ASTRA-FL + Concept Memory Gradual R5 ({cmg_acc.mean():.1f}%)")
    ax_b.set_ylabel("Accuracy (%)", fontweight="bold")
    ax_b.set_ylim(0, 105)
    ax_b.yaxis.set_major_locator(ticker.MultipleLocator(20))
    ax_b.grid(True)
    ax_b.legend(loc="lower right", ncol=3, framealpha=0.93)
    ax_b.set_title("B) Periodic Gradual Drift Aligned to Start at Round 5 — Active-Concept Global Accuracy", fontweight="bold")

    # Painel C: Active Test Loss
    ax_c = axes[2]
    for dr in range(L, n + 1, L):
        ax_c.axvline(dr, color="gray", ls=":", lw=1.0, alpha=0.6)
    for d, col, ls, mk, lbl in [
        (nodrift, c_s, "-", "^", "Stationary"),
        (fa_ab, c_faa, "--", "s", "FedAvg Abrupt"),
        (as_ab, c_asa, "-.", "D", "ASTRA-FL Abrupt"),
        (cm_ab, c_cma, "-", "*", "CM Abrupt"),
        (fa_gr, c_fag, "--", "o", "FedAvg Gradual"),
        (as_gr, c_asg, "-.", "P", "ASTRA-FL Gradual"),
        (cm_gr, c_cmg, "-", "X", "CM Gradual"),
    ]:
        if d["active_loss"] is not None:
            ls_arr = d["active_loss"][:n]
            ax_c.plot(rounds, ls_arr, color=col, ls=ls, lw=2.2 if "CM" in lbl else 1.6, marker=mk, ms=3.5,
                      label=f"{lbl} (mean={ls_arr.mean():.2f})")
    ax_c.set_xlabel("Communication Round", fontweight="bold")
    ax_c.set_ylabel("Active Test Loss", fontweight="bold")
    ax_c.set_xlim(1, n)
    ax_c.xaxis.set_major_locator(ticker.MultipleLocator(5))
    ax_c.grid(True)
    ax_c.legend(loc="upper right", ncol=4, framealpha=0.93, fontsize=8.5)
    ax_c.set_title("C) Official 10k Active-Concept Cross-Entropy Loss", fontweight="bold")

    fig.suptitle(
        "Decomposed 7-Way Evaluation: Abrupt Recovery, Gradual R5 Adaptation & Active Loss\n"
        "(LoRA-CLIP on CIFAR-100, Dirichlet α=0.1, 1 Local Epoch, 20 Clients)",
        fontsize=13.5, fontweight="bold", y=0.995,
    )
    fig.tight_layout(h_pad=2.0)
    p2 = out_dir / "09_astra_7way_multipanel_diagnostics.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Salvo: {p2}")

    # ==========================================
    # FIGURA 3: Dinâmica de Aprendizado com as Oscilações (Quedas, Recuperação e Telemetria dos Slots)
    # ==========================================
    dr_rounds, drops_fa, rec_fa = compute_abrupt_cycle_metrics(faa_acc, L=L)
    _, drops_as, rec_as = compute_abrupt_cycle_metrics(asa_acc, L=L)
    _, drops_cm, rec_cm = compute_abrupt_cycle_metrics(cma_acc, L=L)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12.5, 12.5))
    x_idx = np.arange(len(dr_rounds))
    w_bar = 0.26

    # Painel A: Queda de acurácia em cada choque de drift (R5..R50)
    ax1.axhline(0, color="black", lw=1.0)
    ax1.bar(x_idx - w_bar, drops_fa, width=w_bar, color=c_faa, alpha=0.85, label=f"FedAvg Abrupt (mean drop: {drops_fa.mean():.1f} p.p.)")
    ax1.bar(x_idx, drops_as, width=w_bar, color=c_asa, alpha=0.90, edgecolor="#8d6e10", label=f"ASTRA-FL Abrupt (mean drop: {drops_as.mean():.1f} p.p.)")
    ax1.bar(x_idx + w_bar, drops_cm, width=w_bar, color=c_cma, alpha=0.95, label=f"ASTRA-FL + Concept Memory (mean drop: {drops_cm.mean():.1f} p.p.; R10-50: {drops_cm[1:].mean():.1f} p.p.)")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([f"R{r}\n({'P1→P2' if (r//L)%2==1 else 'P2→P1'})" for r in dr_rounds])
    ax1.set_ylabel("Immediate Shock Drop (p.p.)\n(acc[r-1] − acc[r], lower is better)", fontweight="bold")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", framealpha=0.93)
    ax1.set_title("A) Accuracy Drop at Every Drift Event Across Cycles (Learning from Past Oscillations)", fontweight="bold")

    # Painel B: Rodadas até recuperar >= 90% da acurácia pré-drift
    ax2.bar(x_idx - w_bar, rec_fa, width=w_bar, color=c_faa, alpha=0.85, label=f"FedAvg Abrupt (mean: {rec_fa.mean():.2f} rounds)")
    ax2.bar(x_idx, rec_as, width=w_bar, color=c_asa, alpha=0.90, edgecolor="#8d6e10", label=f"ASTRA-FL Abrupt (mean: {rec_as.mean():.2f} rounds)")
    ax2.bar(x_idx + w_bar, rec_cm, width=w_bar, color=c_cma, alpha=0.95, label=f"ASTRA-FL + Concept Memory (mean: {rec_cm.mean():.2f} rounds; R10-50: {rec_cm[1:].mean():.2f})")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"R{r}" for r in dr_rounds])
    ax2.set_ylabel("Extra Rounds to ≥90% Pre-Drift Acc\n(0 = instant recovery on drift round)", fontweight="bold")
    ax2.set_ylim(0, L + 0.6)
    ax2.yaxis.set_major_locator(ticker.MultipleLocator(1))
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", framealpha=0.93)
    ax2.set_title("B) Recovery Latency per Drift Cycle (Rounds Needed to Restore ≥90% Pre-Shock Accuracy)", fontweight="bold")

    # Painel C: Telemetria da memória sem oráculo (slot ativo + regime)
    if cm_ab["cm_slot"] is not None:
        ax3.step(rounds, cm_ab["cm_slot"], where="mid", color=c_cma, lw=2.4, marker="o", ms=4.0,
                 label="Active Memory Slot (Abrupt)")
    if cm_gr["cm_slot"] is not None:
        ax3.step(rounds, cm_gr["cm_slot"] + 0.06, where="mid", color=c_cmg, lw=2.0, ls="--", marker="x", ms=4.5,
                 label="Active Memory Slot (Gradual R5, +0.06 offset)")
    for t in range(n):
        if ph[t] == 1:
            ax3.axvspan(t + 0.5, t + 1.5, color="#ff7f0e", alpha=0.10, lw=0)
    for dr in range(L, n + 1, L):
        ax3.axvline(dr, color="gray", ls=":", lw=1.0, alpha=0.6)
    ax3.plot([], [], color="#ff7f0e", alpha=0.25, lw=8, label="True Phase 2 Ground Truth (unseen by algorithm)")
    ax3.set_xlabel("Communication Round", fontweight="bold")
    ax3.set_ylabel("Selected Concept Slot ID", fontweight="bold")
    ax3.set_xlim(1, n)
    ax3.xaxis.set_major_locator(ticker.MultipleLocator(5))
    ax3.yaxis.set_major_locator(ticker.MultipleLocator(1))
    ax3.grid(True)
    ax3.legend(loc="upper right", framealpha=0.93)
    ax3.set_title("C) Oracle-Free Concept Identification: Slot Selected Solely from Local Training Probe Loss", fontweight="bold")

    fig.suptitle(
        "Recurrent Drift Recovery Analysis — Concept Memory Without Schedule Oracle",
        fontsize=13.5, fontweight="bold", y=0.995,
    )
    fig.tight_layout(h_pad=2.0)
    p3 = out_dir / "11_concept_memory_recovery_dynamics.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Salvo: {p3}")


if __name__ == "__main__":
    main()

