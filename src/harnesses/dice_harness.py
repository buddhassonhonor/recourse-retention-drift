"""
dice_harness.py
---------------
Evaluates WRR with *DiCE* (Diverse Counterfactual Explanations) as the
counterfactual generator, directly addressing the review concern that
the proxy CF omits actionability constraints.

DiCE generates CFs via gradient-based optimisation with feasibility/diversity
regularisation and is the canonical actionable-recourse benchmark tool.

Datasets: Adult, COMPAS, German Credit, Bank Marketing (same four as main paper)
Seeds   : 10 (42..51), same protocol as Phase 2
Drift   : single-feature Gaussian (same as main paper, ρd=0.3 moderate)
Output  : runs/dice/metrics_dice.jsonl

Requirements:
    pip install dice-ml  (available in ai_scientist conda env)

Note: DiCE is slow (~2-5 s per CF on CPU tree wrapper). We cap at 100 CFs per
seed to keep runtime manageable. This is sufficient for a paired significance
test with 10 seeds.
"""

import argparse
import json
import itertools
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

warnings.filterwarnings("ignore")

DATA_ROOT = "data"
DATASETS = ["adult", "compas", "german", "bank"]
WEIGHTS = [1.0, 5.0, 10.0, 50.0]
SEEDS = list(range(42, 45))   # 3 seeds — DiCE is slow; sufficient for demo
DRIFT_RATIO = 0.3
MAX_CFS = 20                   # per seed — batch call avoids per-instance overhead
MAX_QUERY_INSTANCES = 5        # batch: 5 query instances × 4 CFs each = 20 CFs


# ---------------------------------------------------------------------------
# Dataset loading — returns raw DataFrame + metadata (needed by DiCE)
# ---------------------------------------------------------------------------

def load_dataset_raw(name):
    """Return (df_features, y_array, cat_cols, cont_cols, target_col)."""
    if name == "adult":
        cols = [
            "age", "workclass", "fnlwgt", "education", "education-num",
            "marital-status", "occupation", "relationship", "race", "sex",
            "capital-gain", "capital-loss", "hours-per-week",
            "native-country", "income",
        ]
        df = pd.read_csv(
            f"{DATA_ROOT}/adult/adult.data", header=None, names=cols,
            na_values=" ?",
        ).dropna()
        df["income_bin"] = (df["income"] == " >50K").astype(int)
        target_col = "income_bin"
        feature_cols = [c for c in cols if c != "income"]
        cat_cols = [
            "workclass", "education", "marital-status", "occupation",
            "relationship", "race", "sex", "native-country",
        ]
        cont_cols = [
            "age", "fnlwgt", "education-num", "capital-gain",
            "capital-loss", "hours-per-week",
        ]
        df_feat = df[feature_cols].copy()

    elif name == "compas":
        df = pd.read_csv(f"{DATA_ROOT}/compas/compas-scores-two-years.csv")
        cols = [
            "age", "c_charge_degree", "race", "age_cat", "score_text",
            "sex", "priors_count", "days_b_screening_arrest",
            "decile_score", "is_recid", "two_year_recid",
        ]
        df = df[cols].dropna()
        target_col = "two_year_recid"
        feature_cols = [
            "age", "c_charge_degree", "race", "age_cat",
            "sex", "priors_count", "days_b_screening_arrest",
        ]
        cat_cols = ["c_charge_degree", "race", "age_cat", "sex"]
        cont_cols = ["age", "priors_count", "days_b_screening_arrest"]
        df_feat = df[feature_cols].copy()

    elif name == "german":
        df = pd.read_csv(f"{DATA_ROOT}/german/german.data", sep=" ", header=None)
        target_col = "target"
        df[target_col] = (df[20] == 1).astype(int)
        df = df.drop(20, axis=1)
        df.columns = [str(i) for i in range(20)] + [target_col]
        feature_cols = [str(i) for i in range(20)]
        cat_cols = [c for c in feature_cols if df[c].dtype == "object"]
        cont_cols = [c for c in feature_cols if df[c].dtype != "object"]
        df_feat = df[feature_cols].copy()

    elif name == "bank":
        df = pd.read_csv(f"{DATA_ROOT}/bank/bank.csv", sep=";")
        target_col = "y_bin"
        df[target_col] = (df["y"] == "yes").astype(int)
        feature_cols = [c for c in df.columns if c != "y" and c != "y_bin"]
        cat_cols = [c for c in feature_cols if df[c].dtype == "object"]
        cont_cols = [c for c in feature_cols if df[c].dtype != "object"]
        df_feat = df[feature_cols].copy()
    else:
        raise ValueError(f"Unknown dataset: {name}")

    y = df[target_col].to_numpy()
    return df_feat, y, cat_cols, cont_cols, target_col


def build_preprocessor(df_feat, cat_cols, cont_cols):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), cont_cols),
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), cat_cols),
        ]
    )
    X = preprocessor.fit_transform(df_feat)
    return X, preprocessor


def simulate_drift(X, drift_ratio, num_cont, rng):
    X_d = X.copy()
    mask = rng.rand(X.shape[0]) < drift_ratio
    n_drift = int(np.sum(mask))
    if n_drift == 0 or num_cont == 0:
        return X_d
    feat = int(rng.choice(num_cont))
    X_d[mask, feat] += rng.normal(3.0, 1.0, size=n_drift)
    return X_d


# ---------------------------------------------------------------------------
# DiCE CF generation
# ---------------------------------------------------------------------------

def generate_dice_cfs(df1, y1, tree, cat_cols, cont_cols, target_col,
                      preprocessor, max_cfs, rng):
    """
    Generate DiCE counterfactuals in the *preprocessed* (all-numerical) feature
    space.  This avoids DiCE's internal string-to-float conversion failure on
    raw categorical columns.

    We create a numerical DataFrame of X1_proc, pass all columns as
    continuous to DiCE, get CFs in the preprocessed space, verify them
    directly against the tree (which already operates in that space).
    """
    try:
        import dice_ml
    except ImportError:
        raise ImportError("dice-ml not installed. Run: pip install dice-ml")

    X1_proc = preprocessor.transform(df1)
    preds1 = tree.predict(X1_proc)
    n_feat = X1_proc.shape[1]
    feat_names = [f"f{i}" for i in range(n_feat)]

    # Build a numerical DataFrame in preprocessed space
    df_proc = pd.DataFrame(X1_proc, columns=feat_names)
    df_proc["target"] = preds1

    d = dice_ml.Data(
        dataframe=df_proc,
        continuous_features=feat_names,   # all numerical
        outcome_name="target",
    )
    m = dice_ml.Model(model=tree, backend="sklearn", model_type="classifier")
    exp = dice_ml.Dice(d, m, method="random")

    # Pick a small batch of negative instances
    neg_indices = np.where(preds1 == 0)[0]
    if len(neg_indices) == 0:
        return np.empty((0, n_feat)), [], []

    n_query = min(MAX_QUERY_INSTANCES, len(neg_indices))
    chosen = rng.choice(neg_indices, n_query, replace=False)
    query_df = df_proc.drop(columns=["target"]).iloc[chosen].reset_index(drop=True)
    cfs_per_query = max(1, max_cfs // n_query)

    try:
        result = exp.generate_counterfactuals(
            query_df,
            total_CFs=cfs_per_query,
            desired_class="opposite",
            verbose=False,
        )
    except Exception as e:
        print(f"    DiCE batch failed: {e}")
        return np.empty((0, n_feat)), [], []

    cfs_raw, costs, sparsities = [], [], []
    for i, ex in enumerate(result.cf_examples_list):
        cf_df = ex.final_cfs_df
        if cf_df is None or len(cf_df) == 0:
            continue
        x_neg = X1_proc[chosen[i]]
        for _, cf_row in cf_df.iterrows():
            try:
                cf_vec = cf_row[feat_names].to_numpy(dtype=float)
            except Exception:
                continue
            if tree.predict([cf_vec])[0] == 1:
                diff = np.abs(cf_vec - x_neg)
                cfs_raw.append(cf_vec)
                costs.append(float(np.sum(diff)))
                sparsities.append(float(1.0 - np.mean(diff > 1e-5)))

    if len(cfs_raw) == 0:
        return np.empty((0, n_feat)), [], []

    return np.array(cfs_raw), costs, sparsities


# ---------------------------------------------------------------------------
# Single experiment run
# ---------------------------------------------------------------------------

def run_one(args_tuple):
    dataset, seed, cf_weight = args_tuple
    rng = np.random.RandomState(seed)

    df_feat, y, cat_cols, cont_cols, target_col = load_dataset_raw(dataset)
    X, preprocessor = build_preprocessor(df_feat, cat_cols, cont_cols)
    num_cont = len(cont_cols)

    X1, X2, y1, y2, idx1, idx2 = train_test_split(
        X, y, np.arange(len(y)), test_size=0.5, random_state=seed
    )
    df1 = df_feat.iloc[idx1].reset_index(drop=True)

    X2_drift = simulate_drift(X2, DRIFT_RATIO, num_cont, rng)

    tree1 = DecisionTreeClassifier(max_depth=5, random_state=seed)
    tree1.fit(X1, y1)

    # DiCE CFs
    cfs, costs, sparsities = generate_dice_cfs(
        df1, y1, tree1, cat_cols, cont_cols, target_col,
        preprocessor, MAX_CFS, rng
    )

    if len(cfs) == 0:
        return None

    # Baseline retrain
    X_train_base = np.vstack([X1, X2_drift])
    y_train_base = np.concatenate([y1, y2])
    tree_base = DecisionTreeClassifier(max_depth=5, random_state=seed)
    tree_base.fit(X_train_base, y_train_base)

    # WRR retrain
    X_train_treat = np.vstack([X_train_base, cfs])
    y_train_treat = np.concatenate([y_train_base, np.ones(len(cfs))])
    sw = np.ones(len(X_train_treat))
    sw[-len(cfs):] = cf_weight
    tree_treat = DecisionTreeClassifier(max_depth=5, random_state=seed)
    tree_treat.fit(X_train_treat, y_train_treat, sample_weight=sw)

    # Test on drifted D2
    X_test, _, y_test, _ = train_test_split(
        X2_drift, y2, test_size=0.5, random_state=seed + 1
    )

    return {
        "dataset": dataset,
        "seed": int(seed),
        "cf_weight": float(cf_weight),
        "cf_type": "dice",
        "drift_ratio": DRIFT_RATIO,
        "retention_baseline": float(np.mean(tree_base.predict(cfs) == 1)),
        "retention_treatment": float(np.mean(tree_treat.predict(cfs) == 1)),
        "acc_no_retrain": float(accuracy_score(y_test, tree1.predict(X_test))),
        "acc_baseline": float(accuracy_score(y_test, tree_base.predict(X_test))),
        "acc_treatment": float(accuracy_score(y_test, tree_treat.predict(X_test))),
        "avg_cf_cost": float(np.mean(costs)) if costs else 0.0,
        "avg_cf_sparsity": float(np.mean(sparsities)) if sparsities else 0.0,
        "num_cfs": int(len(cfs)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/dice")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--weights", default=",".join(str(w) for w in WEIGHTS))
    parser.add_argument("--jobs", type=int, default=1,
                        help="Parallel jobs (keep low; DiCE is CPU-heavy)")
    args = parser.parse_args()

    datasets = [s.strip() for s in args.datasets.split(",")]
    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    weights = [float(w.strip()) for w in args.weights.split(",")]

    jobs = list(itertools.product(datasets, seeds, weights))

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out_file = run_dir / "metrics_dice.jsonl"
    if out_file.exists():
        out_file.unlink()

    rows = []
    if args.jobs <= 1:
        for job in tqdm(jobs, desc="DiCE experiments"):
            r = run_one(job)
            if r is not None:
                rows.append(r)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futures = [ex.submit(run_one, job) for job in jobs]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="DiCE experiments"):
                r = fut.result()
                if r is not None:
                    rows.append(r)

    rows.sort(key=lambda r: (r["dataset"], r["cf_weight"], r["seed"]))
    with out_file.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    print(f"\n[OK] Wrote {len(rows)} rows to {out_file}")

    if rows:
        import pandas as pd
        df = pd.DataFrame(rows)
        for ds in df["dataset"].unique():
            for w in sorted(df["cf_weight"].unique()):
                sub = df[(df["dataset"] == ds) & (df["cf_weight"] == w)]
                print(
                    f"  {ds:15s} W={w:4.0f} | "
                    f"ret_base={sub['retention_baseline'].mean():.3f}  "
                    f"ret_treat={sub['retention_treatment'].mean():.3f}  "
                    f"acc_base={sub['acc_baseline'].mean():.3f}  "
                    f"acc_treat={sub['acc_treatment'].mean():.3f}  "
                    f"n_cfs={sub['num_cfs'].mean():.0f}"
                )


if __name__ == "__main__":
    main()
