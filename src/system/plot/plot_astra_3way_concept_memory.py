#!/usr/bin/env python3
"""
ASTRA 3-Way Focused Benchmark:
Comparing Stationary Baseline, ASTRA-FL + Concept Memory Abrupt, and ASTRA-FL + Concept Memory Gradual (R5).
"""

import shutil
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
    "legend.fontsize": 9.5,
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
        g_major = np.empty(n, dtype=float)
        for r in range(1, n + 1):
            st = phase_for_round(r, args, is_drifted_client=True, legacy_gradual_server_hold=False)
            o, d = g_orig[r - 1], g_drift[r - 1]
            if st.phase == "phase1":
                g_active[r - 1] = g_major[r - 1] = o
            elif st.phase == "phase2":
                g_active[r - 1] = g_major[r - 1] = d
            else:
                g_active[r - 1] = (1.0 - st.alpha) * o + st.alpha * d
                # Conceito majoritário avaliado em teste puro; em alpha=0.5 (empate) usa o melhor conceito
                g_major[r - 1] = d if st.alpha > 0.5 else (o if st.alpha < 0.5 else max(o, d))
        return {"active_acc": g_active, "majority_acc": g_major}

    acc = np.array(hf["rs_test_acc"], dtype=float)
    return {"active_acc": acc, "majority_acc": acc}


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


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", choices=["blend", "majority"], default="blend",
                    help="blend: (1-a)*orig + a*drift | majority: teste puro do conceito majoritário")
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--copy-dir", default=None, help="Diretório opcional para copiar a imagem gerada")
    cli = ap.parse_args()
    key = "majority_acc" if cli.metric == "majority" else "active_acc"
    exp_nodrift = "clip_astra_cifar100_a0.1_e1_nodrift"
    exp_cma = "clip_conceptmem_cifar100_a0.1_e1_abrupt_drift"
    exp_cmg = "clip_conceptmem_cifar100_a0.1_e1_gradual_r5_drift"

    out_dir = RESULTS / exp_nodrift
    out_dir.mkdir(parents=True, exist_ok=True)

    nodrift = load_exp_data(exp_nodrift)
    cm_ab = load_exp_data(exp_cma)
    cm_gr = load_exp_data(exp_cmg)

    all_series = [nodrift, cm_ab, cm_gr]
    n = min(len(d[key]) for d in all_series)
    rounds = np.arange(1, n + 1)

    s_acc = nodrift[key][:n]
    cma_acc = cm_ab[key][:n]
    cmg_acc = cm_gr[key][:n]

    alpha = np.array(periodic_gradual_alpha_schedule(n, L=L, legacy=False))
    ceiling = 100.0 * np.maximum(alpha, 1.0 - alpha)
    ph = abrupt_phase(n, L=L)

    # Cores
    c_s = "#2ca02c"    # Verde (Estacionário)
    c_cma = "#0b7285"  # Azul-Petróleo/Teal (ASTRA-FL + Concept Memory Abrupto)
    c_cmg = "#c2185b"  # Magenta/Rubi (ASTRA-FL + Concept Memory Gradual R5)

    fig, ax = plt.subplots(figsize=(13.0, 7.0))

    # Sombreamento de Fase 2 Abrupta
    for t in range(n):
        if ph[t] == 1:
            ax.axvspan(t + 0.5, t + 1.5, color="#ff7f0e", alpha=0.06, lw=0)
    for dr in range(L, n + 1, L):
        ax.axvline(dr, color="gray", linestyle=":", linewidth=1.0, alpha=0.6)

    # 1. Baseline Estacionário
    ax.plot(
        rounds, s_acc, color=c_s, lw=2.7, marker="^", ms=5.2,
        label=f"Stationary Baseline (No Drift) — Peak: {s_acc.max():.1f}%, Mean: {s_acc.mean():.1f}%"
    )

    # 2. ASTRA-FL + Concept Memory Abrupt
    ax.plot(
        rounds, cma_acc, color=c_cma, lw=2.9, marker="*", ms=7.5,
        label=f"ASTRA-FL + Concept Memory Abrupt — Peak: {cma_acc.max():.1f}%, Mean: {cma_acc.mean():.1f}% (2nd Half: {cma_acc[n//2:].mean():.1f}%)"
    )

    # 3. ASTRA-FL + Concept Memory Gradual (R5)
    ax.plot(
        rounds, cmg_acc, color=c_cmg, lw=2.9, marker="X", ms=5.8,
        label=f"ASTRA-FL + Concept Memory Gradual (R5) — Peak: {cmg_acc.max():.1f}%, Mean: {cmg_acc.mean():.1f}% (2nd Half: {cmg_acc[n//2:].mean():.1f}%)"
    )

    # Bayes Ceiling (apenas faz sentido na métrica misturada)
    if cli.metric == "blend":
        ax.plot(
            rounds, ceiling, color="#666666", ls=":", lw=1.5, alpha=0.8,
            label=r"Gradual Bayes Ceiling $\max(\alpha, 1-\alpha)$"
        )
    else:
        ax2 = ax.twinx()
        ax2.step(rounds, alpha, where="mid", color="#7b1fa2", alpha=0.35, lw=1.2, ls="--")
        ax2.set_ylim(0, 4.2)
        ax2.set_yticks([0, 0.5, 1.0])
        ax2.set_ylabel("Gradual α (Phase 2 fraction)", color="#7b1fa2", alpha=0.7)
        ax.plot([], [], color="#7b1fa2", alpha=0.5, ls="--", label="Gradual α schedule (right axis)")
    ax.plot([], [], color="#ff7f0e", alpha=0.22, lw=8, label="Phase 2 active window (Abrupt)")

    ax.set_title(
        "LoRA-CLIP on CIFAR-100 (ASTRA α=0.1, E=1, 20 Clients, Zero Leakage — Drift Starting at Round 5)\n"
        + ("Concept Memory Efficacy: Stationary Baseline vs. Concept Memory in Abrupt & Gradual Drift"
         + ("\nGradual evaluated on the MAJORITY concept (pure official 10k test; tie at α=0.5 → best concept)"
            if cli.metric == "majority" else "")),
        fontweight="bold", fontsize=12.5,
    )
    ax.set_xlabel("Communication Round", fontweight="bold")
    ax.set_ylabel("Global Test Accuracy (%) — Official 10k " + ("Majority Concept" if cli.metric == "majority" else "Active Concept"), fontweight="bold")
    ax.set_xlim(1, n)
    ax.set_ylim(0, 105)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(10))
    ax.grid(True)
    ax.legend(loc="lower right", ncol=1, framealpha=0.94, edgecolor="#cccccc", fontsize=9.3)

    fig.tight_layout()
    out_name = cli.out_name or ("gradual_conceito_majoritario.png" if cli.metric == "majority" else "08_astra_3way_concept_memory.png")
    p_out = out_dir / out_name
    fig.savefig(p_out, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Gerado com sucesso: {p_out}")

    if cli.copy_dir:
        p_art = Path(cli.copy_dir) / out_name
        shutil.copy2(p_out, p_art)
        print(f"[OK] Copiado para: {p_art}")


if __name__ == "__main__":
    main()
