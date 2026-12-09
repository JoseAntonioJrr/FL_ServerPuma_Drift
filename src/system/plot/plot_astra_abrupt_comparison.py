#!/usr/bin/env python3
"""
ASTRA Abrupt Drift Benchmark Plot:
1. Stationary Baseline (FedAvg No Drift)         [Green #2ca02c]
2. FedAvg Periodic Abrupt Drift                  [Red #d62728]
3. ASTRA-FL Periodic Abrupt Drift                [Gold #d4ac0d]
4. ASTRA-FL + Concept Memory Abrupt Drift        [Teal #0b7285]

Evaluated on CIFAR-100 (Dirichlet alpha=0.1, 1 Local Epoch, 20 Clients, Zero Data Leakage)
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
from utils.drift_schedule import phase_for_round

plt.rcParams.update({
    "font.size": 11.5,
    "axes.labelsize": 12.5,
    "axes.titlesize": 12.5,
    "legend.fontsize": 9.3,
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
        args = types.SimpleNamespace(
            drift=True,
            drift_type=str(hf.attrs.get("drift_type", "abrupt")),
            drift_round=int(hf.attrs.get("drift_round", 10)),
            drift_length=int(hf.attrs.get("drift_length", 5)),
            drift_freq=int(hf.attrs.get("drift_freq", L)),
        )
        g_active = np.empty(n, dtype=float)
        for r in range(1, n + 1):
            st = phase_for_round(r, args, is_drifted_client=True, legacy_gradual_server_hold=False)
            if st.phase == "phase1":
                g_active[r - 1] = g_orig[r - 1]
            elif st.phase == "phase2":
                g_active[r - 1] = g_drift[r - 1]
            else:
                g_active[r - 1] = (1.0 - st.alpha) * g_orig[r - 1] + st.alpha * g_drift[r - 1]
        return {"active_acc": g_active}

    acc = np.array(hf["rs_test_acc"], dtype=float)
    return {"active_acc": acc}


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

    parser = argparse.ArgumentParser(description="ASTRA Abrupt Drift Comparison Plot")
    parser.add_argument(
        "--no-fedavg",
        action="store_true",
        help="Omit FedAvg Abrupt Drift and plot only Baseline, ASTRA-FL Abrupt, and ASTRA-FL + Concept Memory Abrupt.",
    )
    parser.add_argument(
        "--out-name",
        type=str,
        default=None,
        help="Optional output filename.",
    )
    parser.add_argument(
        "--copy-dir",
        type=str,
        default=None,
        help="Optional directory to copy the generated plot into.",
    )
    cli = parser.parse_args()

    exp_nodrift = "clip_astra_cifar100_a0.1_e1_nodrift"
    exp_fa_abrupt = "clip_astra_cifar100_a0.1_e1_abrupt_drift"
    exp_aa_abrupt = "clip_astrafl_cifar100_a0.1_e1_abrupt_drift"
    exp_cm_abrupt = "clip_conceptmem_cifar100_a0.1_e1_abrupt_drift"

    out_dir = RESULTS / exp_nodrift
    out_dir.mkdir(parents=True, exist_ok=True)

    nodrift = load_exp_data(exp_nodrift)
    fa_ab = None if cli.no_fedavg else load_exp_data(exp_fa_abrupt)
    aa_ab = load_exp_data(exp_aa_abrupt)
    cm_ab = load_exp_data(exp_cm_abrupt)

    series = [nodrift, aa_ab, cm_ab] + ([fa_ab] if fa_ab is not None else [])
    n = min(len(d["active_acc"]) for d in series)
    rounds = np.arange(1, n + 1)

    s_acc = nodrift["active_acc"][:n]
    fa_acc = fa_ab["active_acc"][:n] if fa_ab is not None else None
    aa_acc = aa_ab["active_acc"][:n]
    cm_acc = cm_ab["active_acc"][:n]

    ph = abrupt_phase(n, L=L)

    color_s = "#2ca02c"    # Verde (Estacionário)
    color_fa = "#d62728"   # Vermelho (FedAvg Abrupto)
    color_aa = "#d4ac0d"   # Amarelo/Ouro (ASTRA-FL Abrupto)
    color_cm = "#0b7285"   # Azul-Petróleo/Teal (ASTRA-FL + Concept Memory Abrupto)

    fig, ax = plt.subplots(figsize=(13.0, 7.0))

    # Sombreamento da Fase 2 (Abrupt)
    for t in range(n):
        if ph[t] == 1:
            ax.axvspan(t + 0.5, t + 1.5, color="#ff7f0e", alpha=0.07, lw=0)

    # Linhas de transição de drift
    for dr in range(L, n + 1, L):
        ax.axvline(dr, color="gray", linestyle=":", linewidth=1.1, alpha=0.65)

    # 1. Stationary Baseline (No Drift)
    ax.plot(
        rounds, s_acc, color=color_s, linewidth=2.7, marker="^", markersize=5.0,
        label="Stationary Baseline (No Drift)"
    )

    # 2. FedAvg Abrupt Drift -> Baseline with Drift (Amarelo/Ouro)
    if fa_acc is not None:
        ax.plot(
            rounds, fa_acc, color=color_aa, linewidth=2.2, linestyle="-", marker="s", markersize=4.2,
            markeredgecolor="#8d6e10", markeredgewidth=0.6, alpha=0.90,
            label="Baseline with Drift"
        )

    # 3. ASTRA-FL Abrupt Drift -> ASTRA-FL DRIFT (Vermelho)
    ax.plot(
        rounds, aa_acc, color=color_fa, linewidth=2.4, linestyle="-", marker="D", markersize=4.5,
        markeredgecolor="#8c1d18", markeredgewidth=0.8, alpha=0.92,
        label="ASTRA-FL DRIFT"
    )

    # 4. ASTRA-FL + Concept Memory Abrupt Drift -> ADAMO-GTL (Azul-Petróleo/Teal)
    ax.plot(
        rounds, cm_acc, color=color_cm, linewidth=2.9, marker="*", markersize=7.5,
        label="ADAMO-GTL"
    )

    ax.plot([], [], color="#ff7f0e", alpha=0.25, linewidth=8, label="Phase 2 active window (Abrupt)")

    subtitle = (
        "Abrupt Drift Comparison: Stationary Baseline vs. ASTRA-FL DRIFT vs. ADAMO-GTL"
        if cli.no_fedavg
        else "Abrupt Drift Comparison: Stationary Baseline vs. Baseline with Drift vs. ASTRA-FL DRIFT vs. ADAMO-GTL"
    )
    ax.set_title(
        "Scenario Abrupt Drift\n" + subtitle,
        fontweight="bold", fontsize=12.5,
    )
    ax.set_xlabel("Communication Round", fontweight="bold")
    ax.set_ylabel("Global Test Accuracy (%) — Official 10k Active Concept", fontweight="bold")
    ax.set_xlim(1, n)
    ax.set_ylim(0, 105)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(10))
    ax.grid(True)
    ax.legend(loc="lower right", ncol=1, framealpha=0.94, edgecolor="#cccccc")

    fig.tight_layout()
    out_name = cli.out_name or ("08_astra_3way_abrupt_comparison.png" if cli.no_fedavg else "08_astra_abrupt_comparison.png")
    p_out = out_dir / out_name
    fig.savefig(p_out, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Salvo: {p_out}")

    if cli.copy_dir:
        p_art = Path(cli.copy_dir) / out_name
        shutil.copy2(p_out, p_art)
        print(f"[OK] Copiado para: {p_art}")


if __name__ == "__main__":
    main()
