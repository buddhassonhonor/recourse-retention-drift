"""
sci_robust_harness.py
=====================
Extended experiment harness for Round-2 revision.

Two new dimensions vs. sci_experiment_harness.py:
  1. CF quality:
       - "simple"  : nearest-positive interpolation at 0.9  (existing proxy)
       - "robust"  : centroid of k=5 nearest positives       (proxy for Upadhyay 2021
                     style — points embedded deeper in the positive region, more
                     likely to survive boundary shifts without RRWR protection)
  2. Drift type:
       - "single"  : Gaussian noise (mu=3, sigma=1) on ONE random feature
       - "multi"   : Gaussian noise (mu=1, sigma=0.5) on ALL features
                     (more realistic distributional shift)

Four conditions per (dataset, seed, drift_type):
  A. simple CF + unconstrained retrain   (= paper's Baseline)
  B. simple CF + RRWR W=5               (= paper's main method)
  C. robust CF + unconstrained retrain  (Upadhyay-proxy baseline)
  D. robust CF + RRWR W=5              (combined best)

Output: one JSONL row per configuration, written to --run-dir/metrics_robust.jsonl
"""

import os, argparse, json
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from pathlib import Path

DATA_ROOT = "data"
GATE_W    = 5.0   # fixed at recommended default for the robust-vs-simple comparison

# ── Dataset loader (identical to sci_experiment_harness.py) ────────────────

def load_dataset(name):
    if name == "adult":
        cols = ['age','workclass','fnlwgt','education','education-num',
                'marital-status','occupation','relationship','race','sex',
                'capital-gain','capital-loss','hours-per-week',
                'native-country','income']
        df = pd.read_csv(f"{DATA_ROOT}/adult/adult.data",
                         header=None, names=cols, na_values=" ?").dropna()
        X = df.drop('income', axis=1)
        y = (df['income'] == ' >50K').astype(int)
    elif name == "compas":
        df = pd.read_csv(f"{DATA_ROOT}/compas/compas-scores-two-years.csv")
        cols = ['age','c_charge_degree','race','age_cat','score_text','sex',
                'priors_count','days_b_screening_arrest','decile_score',
                'is_recid','two_year_recid']
        df = df[cols].dropna()
        X = df.drop(['is_recid','two_year_recid','score_text','decile_score'], axis=1)
        y = df['two_year_recid']
    elif name == "german":
        df = pd.read_csv(f"{DATA_ROOT}/german/german.data", sep=' ', header=None)
        X = df.drop(20, axis=1)
        y = (df[20] == 1).astype(int)
    elif name == "bank":
        df = pd.read_csv(f"{DATA_ROOT}/bank/bank.csv", sep=';')
        X = df.drop('y', axis=1)
        y = (df['y'] == 'yes').astype(int)
    else:
        raise ValueError(f"Unknown dataset: {name}")

    for col in X.columns:
        if X[col].dtype == 'object':
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    return X, y.values

# ── CF generators ───────────────────────────────────────────────────────────

def generate_simple_cfs(X, y_pred, tree, n_cfs=500, rng=None):
    """Nearest-positive-class interpolation at 0.9 (original proxy)."""
    neg_idx = np.where(y_pred == 0)[0]
    pos_idx = np.where(y_pred == 1)[0]
    if len(neg_idx) == 0 or len(pos_idx) == 0:
        return np.array([]).reshape(0, X.shape[1])
    if n_cfs and len(neg_idx) > n_cfs:
        neg_idx = rng.choice(neg_idx, n_cfs, replace=False)
    cfs = []
    for idx in neg_idx:
        x_neg = X[idx]
        dists = np.sum((X[pos_idx] - x_neg) ** 2, axis=1)
        x_pos = X[pos_idx[np.argmin(dists)]]
        cf = x_neg + 0.9 * (x_pos - x_neg)
        if tree.predict([cf])[0] == 1:
            cfs.append(cf)
    return np.array(cfs) if cfs else np.array([]).reshape(0, X.shape[1])


def generate_robust_cfs(X, y_pred, tree, k=5, n_cfs=500, rng=None):
    """
    Centroid of k=5 nearest positive neighbours.
    Points are embedded deeper in the positive region than the simple proxy,
    making them more likely to survive unconstrained retraining — this serves
    as a proxy for the Robust-CF strategy of Upadhyay et al. (2021).
    """
    neg_idx = np.where(y_pred == 0)[0]
    pos_idx = np.where(y_pred == 1)[0]
    if len(neg_idx) == 0 or len(pos_idx) < k:
        return np.array([]).reshape(0, X.shape[1])
    if n_cfs and len(neg_idx) > n_cfs:
        neg_idx = rng.choice(neg_idx, n_cfs, replace=False)
    cfs = []
    for idx in neg_idx:
        x_neg = X[idx]
        dists = np.sum((X[pos_idx] - x_neg) ** 2, axis=1)
        k_nearest = pos_idx[np.argsort(dists)[:k]]
        centroid = X[k_nearest].mean(axis=0)
        if tree.predict([centroid])[0] == 1:
            cfs.append(centroid)
    return np.array(cfs) if cfs else np.array([]).reshape(0, X.shape[1])

# ── Drift simulators ────────────────────────────────────────────────────────

def apply_single_feature_drift(X2, drift_ratio, rng):
    """Gaussian noise (mu=3, sigma=1) on ONE random feature."""
    X2d = X2.copy()
    mask = rng.rand(X2d.shape[0]) < drift_ratio
    feat = rng.choice(X2d.shape[1])
    X2d[mask, feat] += rng.normal(3.0, 1.0, size=np.sum(mask))
    return X2d


def apply_multi_feature_drift(X2, drift_ratio, rng):
    """Gaussian noise (mu=1, sigma=0.5) on ALL features for drifting rows."""
    X2d = X2.copy()
    mask = rng.rand(X2d.shape[0]) < drift_ratio
    X2d[mask] += rng.normal(1.0, 0.5, size=(np.sum(mask), X2d.shape[1]))
    return X2d

# ── Core experiment ──────────────────────────────────────────────────────────

def run_one(dataset, seed, drift_ratio, drift_type, cf_type, run_dir):
    rng = np.random.RandomState(seed)
    X, y = load_dataset(dataset)
    X1, X2, y1, y2 = train_test_split(X, y, test_size=0.5, random_state=seed)

    if drift_type == "single":
        X2d = apply_single_feature_drift(X2, drift_ratio, rng)
    else:
        X2d = apply_multi_feature_drift(X2, drift_ratio, rng)

    # Train M1
    tree1 = DecisionTreeClassifier(max_depth=5, random_state=seed)
    tree1.fit(X1, y1)
    preds1 = tree1.predict(X1)

    # Generate CF cache
    if cf_type == "simple":
        cfs = generate_simple_cfs(X1, preds1, tree1, n_cfs=500, rng=rng)
    else:
        cfs = generate_robust_cfs(X1, preds1, tree1, k=5, n_cfs=500, rng=rng)

    if len(cfs) == 0:
        return None

    X_base   = np.vstack([X1, X2d])
    y_base   = np.concatenate([y1, y2])

    # Condition A / C: unconstrained retrain (no RRWR)
    tree_unc = DecisionTreeClassifier(max_depth=5, random_state=seed)
    tree_unc.fit(X_base, y_base)

    # Condition B / D: RRWR at W=5
    X_aug    = np.vstack([X_base, cfs])
    y_aug    = np.concatenate([y_base, np.ones(len(cfs))])
    w_aug    = np.ones(len(X_aug))
    w_aug[-len(cfs):] = GATE_W
    tree_gate = DecisionTreeClassifier(max_depth=5, random_state=seed)
    tree_gate.fit(X_aug, y_aug, sample_weight=w_aug)

    # Evaluate on drifted test
    X_test, _, y_test, _ = train_test_split(X2d, y2, test_size=0.5,
                                             random_state=seed + 1)
    acc_unc  = accuracy_score(y_test, tree_unc.predict(X_test))
    acc_gate = accuracy_score(y_test, tree_gate.predict(X_test))

    ret_unc  = float(np.mean(tree_unc.predict(cfs)  == 1))
    ret_gate = float(np.mean(tree_gate.predict(cfs) == 1))

    row = {
        "dataset":    dataset,
        "seed":       seed,
        "drift_ratio": float(drift_ratio),
        "drift_type": drift_type,
        "cf_type":    cf_type,
        "num_cfs":    len(cfs),
        "ret_unconstrained": ret_unc,
        "ret_gate_w5":       ret_gate,
        "acc_unconstrained": float(acc_unc),
        "acc_gate_w5":       float(acc_gate),
        "acc_drop_gate":     float(acc_unc - acc_gate),
    }
    with (run_dir / "metrics_robust.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    return row

# ── CLI entry-point ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir",    required=True)
    parser.add_argument("--dataset",    required=True,
                        choices=["adult","compas","german","bank"])
    parser.add_argument("--seed",       type=int, required=True)
    parser.add_argument("--drift-ratio",type=float, default=0.3)
    parser.add_argument("--drift-type", choices=["single","multi"], default="single")
    parser.add_argument("--cf-type",    choices=["simple","robust"], default="simple")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    row = run_one(args.dataset, args.seed, args.drift_ratio,
                  args.drift_type, args.cf_type, run_dir)
    if row:
        print(json.dumps(row, sort_keys=True))

if __name__ == "__main__":
    main()
