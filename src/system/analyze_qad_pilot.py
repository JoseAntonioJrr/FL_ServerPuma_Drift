#!/usr/bin/env python3
"""Summarize QAD pilot HDF5 files into a reproducible CSV table."""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np


METRICS = ("rs_test_acc_orig", "rs_test_acc_drift", "rs_test_acc_clients",
           "rs_test_acc_orig_quant", "rs_test_acc_drift_quant")


def _decode(value):
    return value.decode() if isinstance(value, bytes) else value


def summarize(path: Path):
    with h5py.File(path, "r") as handle:
        drift_round = int(handle.attrs.get("drift_round", 1))
        row = {
            "file": str(path),
            "method": _decode(handle.attrs.get("local_objective", "unknown")),
            "bits": int(handle.attrs.get("fake_quant_bits", 0)),
            "eval_bits": int(handle.attrs.get("eval_quant_bits", 0)),
            "layers": _decode(handle.attrs.get("fake_quant_layers", "all")),
            "qad_ce_weight": float(handle.attrs.get("qad_ce_weight", 0.0)),
            "bin_distance_strength": float(handle.attrs.get("bin_distance_strength", 0.0)),
            "drift_round": drift_round,
        }
        # Drift rounds are 1-based in launch arguments, arrays are 0-based.
        split = max(0, drift_round - 1)
        for metric in METRICS:
            values = np.asarray(handle[metric], dtype=float) if metric in handle else np.array([])
            pre = values[:split]
            post = values[split:]
            row[f"{metric}_final"] = float(values[-1]) if values.size else np.nan
            row[f"{metric}_pre_mean"] = float(pre.mean()) if pre.size else np.nan
            row[f"{metric}_post_mean"] = float(post.mean()) if post.size else np.nan
            row[f"{metric}_post_best"] = float(post.max()) if post.size else np.nan
        sent = np.asarray(handle.get("sended_model_Mb", []), dtype=float)
        received = np.asarray(handle.get("received_from_clients_Mb", []), dtype=float)
        row["sent_mb_final"] = float(sent[-1]) if sent.size else np.nan
        row["received_mb_final"] = float(received[-1]) if received.size else np.nan
        return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="*", type=Path, default=[Path("../results")])
    parser.add_argument("--output", type=Path, default=Path("qad_pilot_summary.csv"))
    args = parser.parse_args()

    files = sorted({path for root in args.roots for path in root.rglob("server_*.h5")
                    if "qad_" in str(path)})
    if not files:
        raise SystemExit("No QAD pilot server HDF5 files found")
    rows = [summarize(path) for path in files]
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} runs to {args.output}")


if __name__ == "__main__":
    main()
