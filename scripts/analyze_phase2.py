"""
Aggregate the unified Phase 2 experiment grid.

Inputs:
    runs/phase2_full/metrics_phase2.jsonl

Outputs:
    summary_main.csv        W=5, single-feature, simple CF, rho=0.3, 10 seeds
    summary_robust.csv      simple vs centroid CF, single-feature, W=5, 30 paired runs
    summary_multidrift.csv  single vs multi drift, simple CF, W=5, 30 paired runs
    stats_tests.csv         paired sign-flip randomization tests
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


T_CRIT = {
    10: 2.262,
    30: 2.045,
}

DATASET_ORDER = ["adult", "compas", "german", "bank"]
DATASET_LABELS = {
    "adult": "Adult",
    "compas": "COMPAS",
    "german": "German Credit",
    "bank": "Bank Marketing",
}


def mean_ci(values):
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    crit = T_CRIT.get(n, 1.96)
    mean = float(np.mean(arr))
    ci = float(crit * np.std(arr, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return mean, ci


def fmt(values, scale=1.0, decimals=1):
    mean, ci = mean_ci(np.asarray(values, dtype=float) * scale)
    return f"{mean:.{decimals}f} ± {ci:.{decimals}f}"


def paired_sign_flip_pvalue(deltas, exact_limit=20, samples=200000, seed=0):
    deltas = np.asarray(deltas, dtype=float)
    observed = abs(float(np.mean(deltas)))
    n = len(deltas)
    if n <= exact_limit:
        stats = []
        for signs in itertools.product([-1.0, 1.0], repeat=n):
            stats.append(abs(float(np.mean(deltas * np.asarray(signs)))))
        stats = np.asarray(stats)
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(samples, n))
        stats = np.abs((signs * deltas).mean(axis=1))
    return float((np.sum(stats >= observed) + 1) / (len(stats) + 1))


def load_metrics(run_dir):
    metrics_file = Path(run_dir) / "metrics_phase2.jsonl"
    if not metrics_file.exists():
        raise FileNotFoundError(metrics_file)
    with metrics_file.open("r", encoding="utf-8") as f:
        return pd.DataFrame(json.loads(line) for line in f if line.strip())


def build_main(df):
    rows = []
    subset = df[
        (df["drift_type"] == "single")
        & (df["cf_type"] == "simple")
        & (df["cf_weight"] == 5.0)
        & (df["drift_ratio"] == 0.3)
    ]
    for dataset in DATASET_ORDER:
        d = subset[subset["dataset"] == dataset]
        rows.append({
            "Dataset": DATASET_LABELS[dataset],
            "N": len(d),
            "Acc Base (%)": fmt(d["acc_baseline"], 100),
            "Acc Treat (%)": fmt(d["acc_treatment"], 100),
            "Ret Base (%)": fmt(d["retention_baseline"], 100),
            "Ret Treat (%)": fmt(d["retention_treatment"], 100),
            "Delta Ret (pp)": f"{((d['retention_treatment'] - d['retention_baseline']) * 100).mean():+.1f}",
            "Mean Cost": fmt(d["avg_cf_cost"], 1, 2),
            "Sparsity (%)": fmt(d["avg_cf_sparsity"], 100),
        })
    return pd.DataFrame(rows)


def build_robust(df):
    rows = []
    subset = df[
        (df["drift_type"] == "single")
        & (df["cf_weight"] == 5.0)
    ]
    for dataset in DATASET_ORDER:
        simple = subset[(subset["dataset"] == dataset) & (subset["cf_type"] == "simple")]
        centroid = subset[(subset["dataset"] == dataset) & (subset["cf_type"] == "centroid")]
        rows.append({
            "Dataset": DATASET_LABELS[dataset],
            "N": len(simple),
            "Simple + Unconstrained Ret (%)": fmt(simple["retention_baseline"], 100),
            "Centroid + Unconstrained Ret (%)": fmt(centroid["retention_baseline"], 100),
            "Simple + WRR Ret (%)": fmt(simple["retention_treatment"], 100),
            "Centroid + WRR Ret (%)": fmt(centroid["retention_treatment"], 100),
        })
    return pd.DataFrame(rows)


def build_multidrift(df):
    rows = []
    subset = df[
        (df["cf_type"] == "simple")
        & (df["cf_weight"] == 5.0)
    ]
    for dataset in DATASET_ORDER:
        single = subset[(subset["dataset"] == dataset) & (subset["drift_type"] == "single")]
        multi = subset[(subset["dataset"] == dataset) & (subset["drift_type"] == "multi")]
        rows.append({
            "Dataset": DATASET_LABELS[dataset],
            "N": len(single),
            "Single Base Ret (%)": fmt(single["retention_baseline"], 100),
            "Single WRR Ret (%)": fmt(single["retention_treatment"], 100),
            "Multi Base Ret (%)": fmt(multi["retention_baseline"], 100),
            "Multi WRR Ret (%)": fmt(multi["retention_treatment"], 100),
        })
    return pd.DataFrame(rows)


def build_tests(df):
    rows = []
    main = df[
        (df["drift_type"] == "single")
        & (df["cf_type"] == "simple")
        & (df["cf_weight"] == 5.0)
        & (df["drift_ratio"] == 0.3)
    ]
    sensitivity = df[
        (df["drift_type"] == "single")
        & (df["cf_type"] == "simple")
        & (df["cf_weight"] == 5.0)
    ]
    for label, subset in [
        ("main_moderate_drift", main),
        ("single_drift_all_ratios", sensitivity),
    ]:
        for dataset in DATASET_ORDER:
            d = subset[subset["dataset"] == dataset]
            ret_delta = (d["retention_treatment"] - d["retention_baseline"]) * 100
            acc_delta = (d["acc_treatment"] - d["acc_baseline"]) * 100
            rows.append({
                "test_family": label,
                "dataset": DATASET_LABELS[dataset],
                "n": len(d),
                "metric": "retention_delta_pp",
                "mean_delta": float(ret_delta.mean()),
                "p_value": paired_sign_flip_pvalue(ret_delta),
            })
            rows.append({
                "test_family": label,
                "dataset": DATASET_LABELS[dataset],
                "n": len(d),
                "metric": "accuracy_delta_pp",
                "mean_delta": float(acc_delta.mean()),
                "p_value": paired_sign_flip_pvalue(acc_delta),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/phase2_full")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    df = load_metrics(run_dir)

    expected = 10
    counts = df.groupby(["dataset", "drift_type", "cf_type", "cf_weight", "drift_ratio"]).size()
    if not (counts == expected).all():
        raise RuntimeError("Not every configuration has exactly 10 seeds.")

    outputs = {
        "summary_main.csv": build_main(df),
        "summary_robust.csv": build_robust(df),
        "summary_multidrift.csv": build_multidrift(df),
        "stats_tests.csv": build_tests(df),
    }
    for name, table in outputs.items():
        path = run_dir / name
        table.to_csv(path, index=False)
        print(f"\n=== {name} ===")
        print(table.to_string(index=False))
        print(f"[OK] wrote {path}")


if __name__ == "__main__":
    main()
