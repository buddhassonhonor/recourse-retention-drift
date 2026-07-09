import argparse
import itertools
import json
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


DATA_ROOT = "data"
DATASETS = ["adult", "compas", "german", "bank"]
DRIFT_RATIOS = [0.1, 0.3, 0.5]
WEIGHTS = [1.0, 5.0, 10.0, 50.0]
SEEDS = list(range(42, 52))


def load_dataset(name):
    if name == "adult":
        cols = [
            "age", "workclass", "fnlwgt", "education", "education-num",
            "marital-status", "occupation", "relationship", "race", "sex",
            "capital-gain", "capital-loss", "hours-per-week",
            "native-country", "income",
        ]
        df = pd.read_csv(
            f"{DATA_ROOT}/adult/adult.data",
            header=None,
            names=cols,
            na_values=" ?",
        ).dropna()
        X = df.drop("income", axis=1)
        y = (df["income"] == " >50K").astype(int).to_numpy()
        cat_cols = [
            "workclass", "education", "marital-status", "occupation",
            "relationship", "race", "sex", "native-country",
        ]
        cont_cols = [
            "age", "fnlwgt", "education-num", "capital-gain",
            "capital-loss", "hours-per-week",
        ]
    elif name == "compas":
        df = pd.read_csv(f"{DATA_ROOT}/compas/compas-scores-two-years.csv")
        cols = [
            "age", "c_charge_degree", "race", "age_cat", "score_text",
            "sex", "priors_count", "days_b_screening_arrest",
            "decile_score", "is_recid", "two_year_recid",
        ]
        df = df[cols].dropna()
        X = df.drop(["is_recid", "two_year_recid", "score_text", "decile_score"], axis=1)
        y = df["two_year_recid"].to_numpy()
        cat_cols = ["c_charge_degree", "race", "age_cat", "sex"]
        cont_cols = ["age", "priors_count", "days_b_screening_arrest"]
    elif name == "german":
        df = pd.read_csv(f"{DATA_ROOT}/german/german.data", sep=" ", header=None)
        X = df.drop(20, axis=1)
        y = (df[20] == 1).astype(int).to_numpy()
        cat_cols = [c for c in X.columns if X[c].dtype == "object"]
        cont_cols = [c for c in X.columns if X[c].dtype != "object"]
    elif name == "bank":
        df = pd.read_csv(f"{DATA_ROOT}/bank/bank.csv", sep=";")
        X = df.drop("y", axis=1)
        y = (df["y"] == "yes").astype(int).to_numpy()
        cat_cols = [c for c in X.columns if X[c].dtype == "object"]
        cont_cols = [c for c in X.columns if X[c].dtype != "object"]
    else:
        raise ValueError(f"Unknown dataset: {name}")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), cont_cols),
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), cat_cols),
        ]
    )
    X_processed = preprocessor.fit_transform(X)
    return X_processed, y, len(cont_cols)


def generate_simple_cfs(X, y_pred, tree, n_cfs, rng):
    neg_idx = np.where(y_pred == 0)[0]
    pos_idx = np.where(y_pred == 1)[0]
    if len(neg_idx) == 0 or len(pos_idx) == 0:
        return np.empty((0, X.shape[1])), [], []
    if n_cfs and len(neg_idx) > n_cfs:
        neg_idx = rng.choice(neg_idx, n_cfs, replace=False)

    cfs, costs, sparsities = [], [], []
    X_pos_pool = X[pos_idx]
    for idx in neg_idx:
        x_neg = X[idx]
        dists = np.sum(np.abs(X_pos_pool - x_neg), axis=1)
        best_pos = X_pos_pool[np.argmin(dists)]

        x_cf = x_neg.copy()
        diffs = np.abs(best_pos - x_neg)
        sorted_indices = np.argsort(diffs)[::-1]
        changed_features = 0
        for feat_idx in sorted_indices:
            if diffs[feat_idx] <= 1e-5:
                continue
            x_cf[feat_idx] = best_pos[feat_idx]
            changed_features += 1
            if tree.predict([x_cf])[0] == 1:
                break

        if tree.predict([x_cf])[0] == 1:
            cfs.append(x_cf)
            costs.append(float(np.sum(np.abs(x_cf - x_neg))))
            sparsities.append(float(1.0 - changed_features / len(x_cf)))

    return np.asarray(cfs), costs, sparsities


def generate_centroid_cfs(X, y_pred, tree, n_cfs, rng, k=5):
    neg_idx = np.where(y_pred == 0)[0]
    pos_idx = np.where(y_pred == 1)[0]
    if len(neg_idx) == 0 or len(pos_idx) < k:
        return np.empty((0, X.shape[1])), [], []
    if n_cfs and len(neg_idx) > n_cfs:
        neg_idx = rng.choice(neg_idx, n_cfs, replace=False)

    cfs, costs, sparsities = [], [], []
    X_pos_pool = X[pos_idx]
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


def simulate_covariate_shift(X, drift_ratio, num_cont, drift_type, rng):
    X_drift = X.copy()
    mask = rng.rand(X.shape[0]) < drift_ratio
    n_drift = int(np.sum(mask))
    if n_drift == 0 or num_cont == 0:
        return X_drift

    if drift_type == "single":
        feat = int(rng.choice(num_cont))
        X_drift[mask, feat] += rng.normal(3.0, 1.0, size=n_drift)
    elif drift_type == "multi":
        noise = rng.normal(1.0, 0.5, size=(n_drift, num_cont))
        X_drift[mask, :num_cont] += noise
    else:
        raise ValueError(f"Unknown drift type: {drift_type}")
    return X_drift


def run_experiment_seed(args_tuple):
    dataset, seed, drift_ratio, cf_weight, drift_type, cf_type, n_cfs = args_tuple
    rng = np.random.RandomState(seed)
    X, y, num_cont = load_dataset(dataset)
    X1, X2, y1, y2 = train_test_split(X, y, test_size=0.5, random_state=seed)
    X2_drift = simulate_covariate_shift(X2, drift_ratio, num_cont, drift_type, rng)

    tree1 = DecisionTreeClassifier(max_depth=5, random_state=seed)
    tree1.fit(X1, y1)
    preds1 = tree1.predict(X1)

    if cf_type == "simple":
        cfs, costs, sparsities = generate_simple_cfs(X1, preds1, tree1, n_cfs, rng)
    elif cf_type == "centroid":
        cfs, costs, sparsities = generate_centroid_cfs(X1, preds1, tree1, n_cfs, rng)
    else:
        raise ValueError(f"Unknown CF type: {cf_type}")

    if len(cfs) == 0:
        return None

    X_train_base = np.vstack([X1, X2_drift])
    y_train_base = np.concatenate([y1, y2])

    tree_base = DecisionTreeClassifier(max_depth=5, random_state=seed)
    tree_base.fit(X_train_base, y_train_base)

    X_train_treat = np.vstack([X_train_base, cfs])
    y_train_treat = np.concatenate([y_train_base, np.ones(len(cfs))])
    sample_weight = np.ones(len(X_train_treat))
    sample_weight[-len(cfs):] = cf_weight

    tree_treat = DecisionTreeClassifier(max_depth=5, random_state=seed)
    tree_treat.fit(X_train_treat, y_train_treat, sample_weight=sample_weight)

    X_test, _, y_test, _ = train_test_split(
        X2_drift,
        y2,
        test_size=0.5,
        random_state=seed + 1,
    )

    return {
        "dataset": dataset,
        "seed": int(seed),
        "drift_ratio": float(drift_ratio),
        "drift_type": drift_type,
        "cf_type": cf_type,
        "cf_weight": float(cf_weight),
        "retention_baseline": float(np.mean(tree_base.predict(cfs) == 1)),
        "retention_treatment": float(np.mean(tree_treat.predict(cfs) == 1)),
        "acc_no_retrain": float(accuracy_score(y_test, tree1.predict(X_test))),
        "acc_baseline": float(accuracy_score(y_test, tree_base.predict(X_test))),
        "acc_treatment": float(accuracy_score(y_test, tree_treat.predict(X_test))),
        "avg_cf_cost": float(np.mean(costs)),
        "avg_cf_sparsity": float(np.mean(sparsities)),
        "num_cfs": int(len(cfs)),
    }


def parse_csv_arg(value, cast):
    return [cast(v.strip()) for v in value.split(",") if v.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--drift-ratios", default=",".join(str(d) for d in DRIFT_RATIOS))
    parser.add_argument("--weights", default=",".join(str(w) for w in WEIGHTS))
    parser.add_argument("--drift-types", default="single")
    parser.add_argument("--cf-types", default="simple")
    parser.add_argument("--n-cfs", type=int, default=300)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = run_dir / "metrics_phase2.jsonl"
    if metrics_file.exists():
        metrics_file.unlink()

    datasets = parse_csv_arg(args.datasets, str)
    seeds = parse_csv_arg(args.seeds, int)
    drift_ratios = parse_csv_arg(args.drift_ratios, float)
    weights = parse_csv_arg(args.weights, float)
    drift_types = parse_csv_arg(args.drift_types, str)
    cf_types = parse_csv_arg(args.cf_types, str)

    jobs = list(itertools.product(
        datasets,
        seeds,
        drift_ratios,
        weights,
        drift_types,
        cf_types,
        [args.n_cfs],
    ))

    rows = []
    if args.jobs <= 1:
        for job in tqdm(jobs, desc="Running Phase 2 experiments"):
            row = run_experiment_seed(job)
            if row is not None:
                rows.append(row)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = [executor.submit(run_experiment_seed, job) for job in jobs]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Running Phase 2 experiments"):
                row = future.result()
                if row is not None:
                    rows.append(row)

    rows.sort(key=lambda r: (
        r["dataset"],
        r["drift_type"],
        r["cf_type"],
        r["cf_weight"],
        r["drift_ratio"],
        r["seed"],
    ))
    with metrics_file.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    print(f"[OK] Wrote {len(rows)} rows to {metrics_file}")


if __name__ == "__main__":
    main()
