"""
Generate figures from the unified Phase 2 grid.

Inputs:
    runs/phase2_full/metrics_phase2.jsonl

Outputs:
    paper/fig1_pareto.png
    paper/fig2_sensitivity.png
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RUN_DIR = Path("runs/phase2_full")
OUT_DIR = Path("paper")
DATASETS = ["adult", "compas", "german", "bank"]
DS_LABELS = {
    "adult": "Adult",
    "compas": "COMPAS",
    "german": "German Credit",
    "bank": "Bank Marketing",
}
WEIGHTS = [1.0, 5.0, 10.0, 50.0]
DRIFT_RATIOS = [0.1, 0.3, 0.5]
W_COLORS = {1.0: "#4C72B0", 5.0: "#DD8452", 10.0: "#55A868", 50.0: "#C44E52"}
W_MARKERS = {1.0: "o", 5.0: "s", 10.0: "^", 50.0: "D"}
T_CRIT_10 = 2.262


def load_df():
    metrics = RUN_DIR / "metrics_phase2.jsonl"
    if not metrics.exists():
        raise FileNotFoundError(metrics)
    with metrics.open("r", encoding="utf-8") as f:
        df = pd.DataFrame(json.loads(line) for line in f if line.strip())
    return df[(df["drift_type"] == "single") & (df["cf_type"] == "simple")]


def ci95(values):
    arr = np.asarray(values, dtype=float)
    return T_CRIT_10 * arr.std(ddof=1) / np.sqrt(len(arr))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_df()

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.flatten()
    for ax_idx, dataset in enumerate(DATASETS):
        ax = axes[ax_idx]
        ds_rows = df[df["dataset"] == dataset]
        base_mean = ds_rows["retention_baseline"].mean() * 100

        ax.axhline(
            base_mean,
            color="gray",
            linestyle="--",
            linewidth=1.2,
            label=f"Baseline mean ({base_mean:.0f}%)",
        )
        ax.axvline(0, color="lightgray", linestyle=":", linewidth=0.8)

        for weight in WEIGHTS:
            w_rows = ds_rows[ds_rows["cf_weight"] == weight]
            x_vals = (w_rows["acc_baseline"] - w_rows["acc_treatment"]) * 100
            y_vals = w_rows["retention_treatment"] * 100
            ax.scatter(
                x_vals,
                y_vals,
                color=W_COLORS[weight],
                marker=W_MARKERS[weight],
                s=46,
                alpha=0.75,
                label=f"W={int(weight)}",
                zorder=3,
            )

        ax.set_title(DS_LABELS[dataset], fontsize=13, fontweight="bold")
        ax.set_xlabel("Accuracy Drop (pp)", fontsize=11)
        ax.set_ylabel("CF Retention Rate (%)", fontsize=11)
        ax.set_ylim([-5, 108])
        ax.tick_params(labelsize=10)
        ax.grid(True, alpha=0.3)
        if ax_idx == 0:
            ax.legend(fontsize=9, loc="lower right", framealpha=0.85)

    fig.suptitle("Pareto Frontier: CF Retention vs. Accuracy Drop", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_pareto.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.flatten()
    for ax_idx, dataset in enumerate(DATASETS):
        ax = axes[ax_idx]
        ds_rows = df[df["dataset"] == dataset]

        for weight in WEIGHTS:
            means, cis = [], []
            for drift_ratio in DRIFT_RATIOS:
                subset = ds_rows[
                    (ds_rows["cf_weight"] == weight)
                    & (np.isclose(ds_rows["drift_ratio"], drift_ratio))
                ]
                delta = (subset["retention_treatment"] - subset["retention_baseline"]) * 100
                means.append(delta.mean())
                cis.append(ci95(delta))

            ax.errorbar(
                DRIFT_RATIOS,
                means,
                yerr=cis,
                color=W_COLORS[weight],
                marker=W_MARKERS[weight],
                markersize=7,
                linewidth=1.8,
                capsize=4,
                label=f"W={int(weight)}",
            )

        ax.axhline(0, color="gray", linestyle="--", linewidth=1, alpha=0.6)
        ax.set_title(DS_LABELS[dataset], fontsize=13, fontweight="bold")
        ax.set_xlabel("Drift Ratio", fontsize=11)
        ax.set_ylabel("Delta Retention (pp)", fontsize=11)
        ax.set_xticks(DRIFT_RATIOS)
        ax.tick_params(labelsize=10)
        ax.grid(True, alpha=0.3)
        if ax_idx == 0:
            ax.legend(fontsize=9, loc="upper left", framealpha=0.85)

    fig.suptitle("Retention Improvement vs. Drift Ratio", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("[OK] Saved paper/fig1_pareto.png")
    print("[OK] Saved paper/fig2_sensitivity.png")


if __name__ == "__main__":
    main()
