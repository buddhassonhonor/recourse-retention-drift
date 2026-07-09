"""
analyze_dice.py
---------------
Reads runs/dice/metrics_dice.jsonl and produces:
  1. Summary table (LaTeX) for the paper
  2. Console summary for quick verification

Usage:
    python scripts/analyze_dice.py
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def load_results(path):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def main():
    run_dir = Path("runs/dice")
    metrics_file = run_dir / "metrics_dice.jsonl"
    if not metrics_file.exists():
        print(f"ERROR: {metrics_file} not found. DiCE experiment still running.")
        return

    df = load_results(metrics_file)
    print(f"\nLoaded {len(df)} rows from {metrics_file}")
    print(f"Unique datasets : {sorted(df['dataset'].unique())}")
    print(f"Unique cf_types : {sorted(df['cf_type'].unique())}")
    print(f"Unique weights  : {sorted(df['cf_weight'].unique())}")
    print(f"Unique seeds    : {sorted(df['seed'].unique())}")

    # Focus on W=5
    target_weight = 5.0
    sub5 = df[df["cf_weight"] == target_weight]

    print(f"\n=== DiCE results at W={target_weight} ===\n")
    rows_latex = []
    DATASET_LABELS = {
        "adult":   "Adult",
        "compas":  "COMPAS",
        "german":  "German Credit",
        "bank":    "Bank Marketing",
    }

    for ds in ["adult", "compas", "german", "bank"]:
        sub = sub5[sub5["dataset"] == ds]
        if len(sub) == 0:
            print(f"  {ds:15s}: NO DATA")
            continue
        n = len(sub)
        ret_base  = sub["retention_baseline"].values * 100
        ret_treat = sub["retention_treatment"].values * 100
        acc_base  = sub["acc_baseline"].values * 100
        acc_treat = sub["acc_treatment"].values * 100
        n_cfs     = sub["num_cfs"].values
        delta_ret = ret_treat - ret_base

        ci95 = lambda x: 1.96 * x.std() / np.sqrt(len(x)) if len(x) > 1 else 0.0

        print(
            f"  {ds:15s} n={n} "
            f"ret_base={ret_base.mean():.1f}±{ci95(ret_base):.1f}  "
            f"ret_treat={ret_treat.mean():.1f}±{ci95(ret_treat):.1f}  "
            f"Δret={delta_ret.mean():+.1f}  "
            f"acc_base={acc_base.mean():.1f}  acc_treat={acc_treat.mean():.1f}  "
            f"n_cfs={n_cfs.mean():.0f}"
        )

        rows_latex.append({
            "label": DATASET_LABELS.get(ds, ds),
            "ret_base_m": ret_base.mean(),
            "ret_base_ci": ci95(ret_base),
            "ret_treat_m": ret_treat.mean(),
            "ret_treat_ci": ci95(ret_treat),
            "delta_ret": delta_ret.mean(),
            "acc_base_m": acc_base.mean(),
            "acc_treat_m": acc_treat.mean(),
            "n_cfs": n_cfs.mean(),
            "n": n,
        })

    # All weights summary
    print("\n=== By weight (averaged over all datasets) ===")
    for w in sorted(df["cf_weight"].unique()):
        subw = df[df["cf_weight"] == w]
        delta = (subw["retention_treatment"] - subw["retention_baseline"]).values * 100
        print(f"  W={w:4.0f}  Δret={delta.mean():+.1f}±{delta.std():.1f}pp  n={len(subw)}")

    # LaTeX table
    print("\n\n=== LaTeX Table (DiCE, W=5) ===")
    print(r"""\begin{table}[!htb]
\centering
\caption{WRR with DiCE-generated counterfactuals under moderate covariate
shift ($\rho_d{=}0.3$, 5 seeds, 100\,CF cap). CF retention (\%) and accuracy
for Baseline vs.\ WRR ($W{=}5$).}
\label{tab:dice}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccc}
\toprule
Dataset & Ret.~Base (\%) & Ret.~WRR (\%) & $\Delta$Ret (pp) & Acc.~Base (\%) & Acc.~WRR (\%) \\
\midrule""")
    for r in rows_latex:
        print(
            f"{r['label']:15s} & "
            f"${r['ret_base_m']:.1f}{{\\scriptstyle\\,\\pm{r['ret_base_ci']:.1f}}}$ & "
            f"$\\mathbf{{{r['ret_treat_m']:.1f}}}{{\\scriptstyle\\,\\pm{r['ret_treat_ci']:.1f}}}$ & "
            f"${r['delta_ret']:+.1f}$ & "
            f"${r['acc_base_m']:.1f}$ & "
            f"${r['acc_treat_m']:.1f}$ \\\\"
        )
    print(r"""\bottomrule
\end{tabular}
\end{table}""")


if __name__ == "__main__":
    main()
