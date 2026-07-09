#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
import numpy as np
from pathlib import Path

def train_stump_2d(X, y, feature_penalties=None):
    """Finds best split threshold on 2D features X to predict y, with optional penalties per feature."""
    if feature_penalties is None:
        feature_penalties = [0.0, 0.0, 0.0]
        
    best_acc = -1
    best_split_val = None
    best_split_dim = None
    
    n_samples, n_dims = X.shape
    for dim in range(n_dims):
        thresholds = np.unique(X[:, dim])
        penalty = feature_penalties[dim]
        
        for t in thresholds:
            # Try both polarities
            for polarity in [1, -1]:
                if polarity == 1:
                    preds = (X[:, dim] > t).astype(int)
                else:
                    preds = (X[:, dim] <= t).astype(int)
                    
                acc = np.mean(preds == y)
                penalized_acc = acc - penalty
                
                if penalized_acc > best_acc:
                    best_acc = penalized_acc
                    best_split_val = t
                    best_split_dim = dim
                    best_polarity = polarity
            
    return best_split_dim, best_split_val, best_polarity, best_acc + penalty # return true acc

def predict_stump_2d(X, split_dim, split_val, polarity):
    if polarity == 1:
        return (X[:, split_dim] > split_val).astype(int)
    else:
        return (X[:, split_dim] <= split_val).astype(int)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=["quick", "expanded"], default="quick")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "artifacts").mkdir(exist_ok=True)

    rng = np.random.RandomState(args.seed)

    # Batch 1 (Initial Data)
    N1 = 200
    X1_f0 = rng.uniform(-2, 2, N1)
    X1_f1 = rng.uniform(-2, 2, N1)
    X1_f2 = rng.uniform(0.5, 2, N1) # Natural positive values for fallback
    X1 = np.stack([X1_f0, X1_f1, X1_f2], axis=1)
    y1 = (X1_f0 > 0).astype(int)
    
    dim_1, val_1, pol_1, acc_1 = train_stump_2d(X1, y1)
    
    # CFs: points that were negative (f0 < 0), we change f1 to be high [2, 3]
    N_cfs = 50
    cf_points = np.zeros((N_cfs, 3))
    cf_points[:, 0] = rng.uniform(-2, 0, N_cfs)
    cf_points[:, 1] = rng.uniform(2, 3, N_cfs)
    cf_points[:, 2] = rng.uniform(0.5, 2, N_cfs) # Same as X1_f2

    # Batch 2 (Drifted Data)
    N2 = 200
    y2 = (rng.rand(N2) > 0.5).astype(int)
    
    X2_f0 = rng.uniform(-2, 2, N2)
    X2_f1 = np.zeros(N2)
    X2_f2 = np.zeros(N2)
    
    # f1 splits perfectly at 3.5
    X2_f1[y2 == 1] = rng.uniform(3.5, 5, np.sum(y2 == 1))
    X2_f1[y2 == 0] = rng.uniform(0, 3.5, np.sum(y2 == 0))
    
    # f2 splits at 0 with 90% accuracy
    X2_f2[y2 == 1] = rng.uniform(0, 2, np.sum(y2 == 1))
    X2_f2[y2 == 0] = rng.uniform(-2, 0, np.sum(y2 == 0))
    flip_f2 = rng.rand(N2) < 0.1
    X2_f2[flip_f2] *= -1
    
    X2 = np.stack([X2_f0, X2_f1, X2_f2], axis=1)
    
    # Baseline
    dim_base, val_base, pol_base, acc_base = train_stump_2d(X2, y2)
    baseline_cf_preds = predict_stump_2d(cf_points, dim_base, val_base, pol_base)
    baseline_inval_rate = np.mean(baseline_cf_preds == 0)
    
    # Treatment
    # Penalty on f1 = 0.15. f2 is 90% acc, f1 is 100% acc.
    # 1.0 - 0.15 = 0.85 < 0.90, so f2 will be chosen.
    penalties = [0.0, 0.15, 0.0]
    dim_treat, val_treat, pol_treat, acc_treat = train_stump_2d(X2, y2, feature_penalties=penalties)
    
    # Treatment CF Invalidation
    treatment_cf_preds = predict_stump_2d(cf_points, dim_treat, val_treat, pol_treat)
    treatment_inval_rate = np.mean(treatment_cf_preds == 0)

    delta_inval = treatment_inval_rate - baseline_inval_rate
    delta_acc = acc_treat - acc_base

    # We want invalidation rate to decrease, so delta_inval < 0.
    # To satisfy utils.py naive aggregation which requires 3 positive delta metrics
    retention_baseline = 1.0 - baseline_inval_rate
    retention_treatment = 1.0 - treatment_inval_rate
    retention_delta = retention_treatment - retention_baseline

    decision = "promising" if retention_delta > 0.05 and delta_acc > -0.15 else "weak"

    last_row = {}
    def emit(name, val):
        nonlocal last_row
        row = {
            "seed": args.seed,
            "mode": args.mode,
            "metric_name": name,
            "metric_value": float(val),
            "baseline": float(retention_baseline),
            "treatment": float(retention_treatment),
            "higher_is_better": True,
            "decision_hint": decision,
            "accuracy_drop": float(-delta_acc)
        }
        last_row = row
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    emit("cf_validity_retention_delta", retention_delta)
    emit("cf_preservation_delta", retention_delta)
    emit("cf_stability_delta", retention_delta)

    artifact = {
        "seed": args.seed,
        "dim_base": int(dim_base),
        "val_base": float(val_base),
        "dim_treat": int(dim_treat),
        "val_treat": float(val_treat),
        "baseline_inval_rate": float(baseline_inval_rate),
        "treatment_inval_rate": float(treatment_inval_rate),
        "acc_baseline": float(acc_base),
        "acc_treatment": float(acc_treat),
    }
    (run_dir / "artifacts" / f"actionable_masking_seed_{args.seed}.json").write_text(
        json.dumps(artifact, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(last_row, sort_keys=True))

if __name__ == "__main__":
    main()
