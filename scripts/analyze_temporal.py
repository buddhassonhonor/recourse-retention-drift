"""
analyze_temporal.py
-------------------
Reads runs/temporal/metrics_temporal.jsonl and produces:
  1. Summary table (LaTeX) for the paper
  2. Paired sign-flip randomization test for retention gain
  3. Console summary for quick verification
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon


def sign_flip_test(diffs, n_permutations=10000, rng_seed=42):
    """Paired sign-flip (randomization) test: H0 = mean difference is 0."""
    rng = np.random.RandomState(rng_seed)
    obs = np.mean(diffs)
    count = 0
    for _ in range(n_permutations):
        signs = rng.choice([-1, 1], size=len(diffs))
        perm_mean = np.mean(signs * np.abs(diffs))
        if abs(perm_mean) >= abs(obs):
            count += 1
    return obs, count / n_permutations


def load_results(path):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def summarize(df, cf_type="simple", weight=5.0):
    sub = df[(df["cf_type"] == cf_type) & (df["cf_weight"] == weight)]
    ret_base = sub["retention_baseline"].values * 100
    ret_treat = sub["retention_treatment"].values * 100
    acc_base  = sub["acc_baseline"].values * 100
    acc_treat = sub["acc_treatment"].values * 100
    delta_ret = ret_treat - ret_base
    delta_acc = acc_treat - acc_base

    obs_ret, p_ret = sign_flip_test(delta_ret)
    obs_acc, p_acc = sign_flip_test(delta_acc)

    ci95_ret_b = 1.96 * ret_base.std() / np.sqrt(len(ret_base))
    ci95_ret_t = 1.96 * ret_treat.std() / np.sqrt(len(ret_treat))
    ci95_acc_b = 1.96 * acc_base.std() / np.sqrt(len(acc_base))
    ci95_acc_t = 1.96 * acc_treat.std() / np.sqrt(len(acc_treat))

    print(f"\n=== cf_type={cf_type}  W={weight}  n={len(sub)} seeds ===")
    print(f"  Ret  Base : {ret_base.mean():.1f} ± {ci95_ret_b:.1f}%")
    print(f"  Ret  Treat: {ret_treat.mean():.1f} ± {ci95_ret_t:.1f}%   ΔRet={obs_ret:.1f}pp  p={p_ret:.4f}")
    print(f"  Acc  Base : {acc_base.mean():.1f} ± {ci95_acc_b:.1f}%")
    print(f"  Acc  Treat: {acc_treat.mean():.1f} ± {ci95_acc_t:.1f}%   ΔAcc={obs_acc:.1f}pp  p={p_acc:.4f}")
    print(f"  N_CFs avg : {sub['num_cfs'].mean():.0f}")

    return {
        "cf_type": cf_type,
        "weight": weight,
        "ret_base_mean": ret_base.mean(),
        "ret_base_ci": ci95_ret_b,
        "ret_treat_mean": ret_treat.mean(),
        "ret_treat_ci": ci95_ret_t,
        "delta_ret": obs_ret,
        "p_ret": p_ret,
        "acc_base_mean": acc_base.mean(),
        "acc_base_ci": ci95_acc_b,
        "acc_treat_mean": acc_treat.mean(),
        "acc_treat_ci": ci95_acc_t,
        "delta_acc": obs_acc,
        "p_acc": p_acc,
        "n_seeds": len(sub),
    }


def main():
    run_dir = Path("runs/temporal")
    metrics_file = run_dir / "metrics_temporal.jsonl"
    if not metrics_file.exists():
        print(f"ERROR: {metrics_file} not found. Run temporal_harness.py first.")
        return

    df = load_results(metrics_file)
    print(f"\nLoaded {len(df)} rows from {metrics_file}")
    print(f"Unique cf_types : {sorted(df['cf_type'].unique())}")
    print(f"Unique cf_weights: {sorted(df['cf_weight'].unique())}")
    print(f"Unique seeds    : {sorted(df['seed'].unique())}")
    print(f"Dataset         : {df['dataset'].unique()}")

    results = []
    for ct in ["simple", "centroid"]:
        for w in [1.0, 5.0, 10.0, 50.0]:
            sub = df[(df["cf_type"] == ct) & (df["cf_weight"] == w)]
            if len(sub) > 0:
                r = summarize(df, cf_type=ct, weight=w)
                results.append(r)

    # LaTeX table for W=5, simple and centroid
    print("\n\n=== LaTeX Table (W=5, simple and centroid) ===")
    print(r"""\begin{table}[t]
\centering
\caption{Temporal-drift evaluation on Bank Marketing (natural temporal split,
no injected noise). CF retention and accuracy under unconstrained retraining
(Baseline) vs.\ WRR ($W{=}5$). Values are mean\,$\pm$\,95\% CI over
10 random seeds (CF cache sampling only; the temporal split is fixed).
$p$-values from paired sign-flip randomization tests.}
\label{tab:temporal}
\small""")
    print(r"\begin{tabular}{lcccccc}")
    print(r"\toprule")
    print(r"CF type & Ret.\ Base (\%) & Ret.\ WRR (\%) & $\Delta$Ret (pp) & "
          r"Acc.\ Base (\%) & Acc.\ WRR (\%) & $p$-value \\")
    print(r"\midrule")
    for ct in ["simple", "centroid"]:
        sub_r = [r for r in results if r["cf_type"] == ct and r["weight"] == 5.0]
        if sub_r:
            r = sub_r[0]
            label = "Simple CF" if ct == "simple" else "Centroid CF"
            print(
                f"{label} & "
                f"${r['ret_base_mean']:.1f}\\scriptstyle{{\\,\\pm{r['ret_base_ci']:.1f}}}$ & "
                f"$\\mathbf{{{r['ret_treat_mean']:.1f}}}\\scriptstyle{{\\,\\pm{r['ret_treat_ci']:.1f}}}$ & "
                f"${r['delta_ret']:+.1f}$ & "
                f"${r['acc_base_mean']:.1f}\\scriptstyle{{\\,\\pm{r['acc_base_ci']:.1f}}}$ & "
                f"${r['acc_treat_mean']:.1f}\\scriptstyle{{\\,\\pm{r['acc_treat_ci']:.1f}}}$ & "
                f"${r['p_ret']:.4f}$ \\\\"
            )
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()
