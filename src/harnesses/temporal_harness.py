"""
temporal_harness.py
-------------------
Evaluates WRR under *natural* temporal drift using bank-full.csv.

The records in bank-full.csv follow the order in which phone-campaign
contacts were made (2008-2010).  We use the first 50% of rows as D1 and the
second 50% as D2 WITHOUT injecting any artificial Gaussian noise.  This
constitutes a real covariate/concept drift scenario caused by temporal shift
in customer behaviour and campaign patterns.

Output: runs/temporal/metrics_temporal.jsonl
Columns: seed, split_seed, cf_weight, cf_type,
         retention_baseline, retention_treatment,
         acc_no_retrain, acc_baseline, acc_treatment,
         avg_cf_cost, avg_cf_sparsity, num_cfs,
         n_d1, n_d2, n_test, p_ret, p_acc
"""

import argparse
import json
import itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

DATA_ROOT = "data"
WEIGHTS = [1.0, 5.0, 10.0, 50.0]
SEEDS = list(range(42, 52))   # 10 seeds; used only for CF-cache sampling


# ---------------------------------------------------------------------------
# Data loading — bank-full in original temporal order
# ---------------------------------------------------------------------------

def load_bank_full_temporal():
    """Load bank-full.csv preserving original row order (temporal)."""
    df = pd.read_csv(f"{DATA_ROOT}/bank/bank-full.csv", sep=";")
    X = df.drop("y", axis=1)
    y = (df["y"] == "yes").astype(int).to_numpy()
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    cont_cols = [c for c in X.columns if X[c].dtype != "object"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), cont_cols),
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), cat_cols),
        ]
    )
    X_proc = preprocessor.fit_transform(X)
    return X_proc, y


# ---------------------------------------------------------------------------
# CF generation (simple greedy feature-flip proxy, one-hot safe)
# ---------------------------------------------------------------------------

def generate_simple_cfs(X, y_pred, tree, n_cfs, rng):
    neg_idx = np.where(y_pred == 0)[0]
    pos_idx = np.where(y_pred == 1)[0]
    if len(neg_idx) == 0 or len(pos_idx) == 0:
        return np.empty((0, X.shape[1])), [], []
    if n_cfs and len(neg_idx) > n_cfs:
        neg_idx = rng.choice(neg_idx, n_cfs, replace=False)

    X_pos_pool = X[pos_idx]
    cfs, costs, sparsities = [], [], []
    for idx in neg_idx:
        x_neg = X[idx]
        dists = np.sum(np.abs(X_pos_pool - x_neg), axis=1)
        best_pos = X_pos_pool[np.argmin(dists)]

        x_cf = x_neg.copy()
        diffs = np.abs(best_pos - x_neg)
        sorted_idx = np.argsort(diffs)[::-1]
        changed = 0
        for fi in sorted_idx:
            if diffs[fi] <= 1e-5:
                continue
            x_cf[fi] = best_pos[fi]
            changed += 1
            if tree.predict([x_cf])[0] == 1:
                break
        if tree.predict([x_cf])[0] == 1:
            cfs.append(x_cf)
            costs.append(float(np.sum(np.abs(x_cf - x_neg))))
            sparsities.append(float(1.0 - changed / len(x_cf)))

    return np.asarray(cfs), costs, sparsities


def generate_centroid_cfs(X, y_pred, tree, n_cfs, rng, k=5):
    neg_idx = np.where(y_pred == 0)[0]
    pos_idx = np.where(y_pred == 1)[0]
    if len(neg_idx) == 0 or len(pos_idx) < k:
        return np.empty((0, X.shape[1])), [], []
    if n_cfs and len(neg_idx) > n_cfs:
        neg_idx = rng.choice(neg_idx, n_cfs, replace=False)

    X_pos_pool = X[pos_idx]
    cfs, costs, sparsities = [], [], []
    for idx in neg_idx:
        x_neg = X[idx]
        dists = np.sum(np.abs(X_pos_pool - x_neg), axis=1)
        centroid = X_pos_pool[np.argsort(dists)[:k]].mean(axis=0)
        if tree.predict([centroid])[0] == 1:
            cfs.append(centroid)
            diffs = np.abs(centroid - x_neg)
            costs.append(float(np.sum(diffs)))
            sparsities.append(float(1.0 - np.mean(diffs > 1e-5)))

    return np.asarray(cfs), costs, sparsities


# ---------------------------------------------------------------------------
# Single experiment run
# ---------------------------------------------------------------------------

def run_one(args_tuple):
    seed, cf_weight, cf_type, n_cfs, X, y = args_tuple
    rng = np.random.RandomState(seed)

    # Temporal 50/50 split — fixed, no shuffle
    n = len(y)
    half = n // 2
    X1, y1 = X[:half], y[:half]
    X2, y2 = X[half:], y[half:]

    # Held-out test from D2 (last 20%)
    n2 = len(y2)
    split = int(0.8 * n2)
    X2_train, X2_test = X2[:split], X2[split:]
    y2_train, y2_test = y2[:split], y2[split:]

    tree1 = DecisionTreeClassifier(max_depth=5, random_state=seed)
    tree1.fit(X1, y1)
    preds1 = tree1.predict(X1)

    if cf_type == "simple":
        cfs, costs, sparsities = generate_simple_cfs(X1, preds1, tree1, n_cfs, rng)
    else:
        cfs, costs, sparsities = generate_centroid_cfs(X1, preds1, tree1, n_cfs, rng)

    if len(cfs) == 0:
        return None

    X_train_base = np.vstack([X1, X2_train])
    y_train_base = np.concatenate([y1, y2_train])

    tree_base = DecisionTreeClassifier(max_depth=5, random_state=seed)
    tree_base.fit(X_train_base, y_train_base)

    X_train_treat = np.vstack([X_train_base, cfs])
    y_train_treat = np.concatenate([y_train_base, np.ones(len(cfs))])
    sw = np.ones(len(X_train_treat))
    sw[-len(cfs):] = cf_weight

    tree_treat = DecisionTreeClassifier(max_depth=5, random_state=seed)
    tree_treat.fit(X_train_treat, y_train_treat, sample_weight=sw)

    ret_base = float(np.mean(tree_base.predict(cfs) == 1))
    ret_treat = float(np.mean(tree_treat.predict(cfs) == 1))
    acc_nr = float(accuracy_score(y2_test, tree1.predict(X2_test)))
    acc_base = float(accuracy_score(y2_test, tree_base.predict(X2_test)))
    acc_treat = float(accuracy_score(y2_test, tree_treat.predict(X2_test)))

    return {
        "dataset": "bank_full_temporal",
        "seed": int(seed),
        "cf_weight": float(cf_weight),
        "cf_type": cf_type,
        "retention_baseline": ret_base,
        "retention_treatment": ret_treat,
        "acc_no_retrain": acc_nr,
        "acc_baseline": acc_base,
        "acc_treatment": acc_treat,
        "avg_cf_cost": float(np.mean(costs)) if costs else 0.0,
        "avg_cf_sparsity": float(np.mean(sparsities)) if sparsities else 0.0,
        "num_cfs": int(len(cfs)),
        "n_d1": int(half),
        "n_d2_train": int(split),
        "n_test": int(n2 - split),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/temporal")
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--weights", default=",".join(str(w) for w in WEIGHTS))
    parser.add_argument("--cf-types", default="simple,centroid")
    parser.add_argument("--n-cfs", type=int, default=300)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    weights = [float(w.strip()) for w in args.weights.split(",")]
    cf_types = [c.strip() for c in args.cf_types.split(",")]

    print("Loading bank-full (temporal order)...")
    X, y = load_bank_full_temporal()
    print(f"  Total rows: {len(y)}  |  positive rate: {y.mean():.3f}")

    jobs = [
        (seed, w, ct, args.n_cfs, X, y)
        for seed, w, ct in itertools.product(seeds, weights, cf_types)
    ]

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out_file = run_dir / "metrics_temporal.jsonl"
    if out_file.exists():
        out_file.unlink()

    rows = []
    if args.jobs <= 1:
        for job in tqdm(jobs, desc="Temporal experiments"):
            r = run_one(job)
            if r is not None:
                rows.append(r)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futures = [ex.submit(run_one, job) for job in jobs]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Temporal experiments"):
                r = fut.result()
                if r is not None:
                    rows.append(r)

    rows.sort(key=lambda r: (r["cf_type"], r["cf_weight"], r["seed"]))
    with out_file.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    print(f"\n[OK] Wrote {len(rows)} rows to {out_file}")

    # Quick summary
    import pandas as pd  # local import to keep top-level clean
    df = pd.DataFrame(rows)
    for ct in df["cf_type"].unique():
        for w in sorted(df["cf_weight"].unique()):
            sub = df[(df["cf_type"] == ct) & (df["cf_weight"] == w)]
            print(
                f"  cf_type={ct} W={w:4.0f} | "
                f"ret_base={sub['retention_baseline'].mean():.3f}  "
                f"ret_treat={sub['retention_treatment'].mean():.3f}  "
                f"acc_base={sub['acc_baseline'].mean():.3f}  "
                f"acc_treat={sub['acc_treatment'].mean():.3f}"
            )


if __name__ == "__main__":
    main()
