"""
Reviewer-motivated experiments for recourse-retention retraining.

The script complements the existing Phase 2 harness with experiments requested
by the review audit:
  - baseline disentangling (B0/B1/B2/RRWR),
  - cache hold-out,
  - future-cache generalization,
  - posterior/label drift,
  - weighted tree-ensemble learners,
  - Bank Marketing temporal diagnostics,
  - one-hot/actionability validity checks.

Outputs are written under runs/reviewer by default.
"""

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm


DATA_ROOT = "data"
DATASETS = ["adult", "compas", "german", "bank"]
DATASET_LABELS = {
    "adult": "Adult",
    "compas": "COMPAS",
    "german": "German Credit",
    "bank": "Bank Marketing",
}
LABEL_DRIFT_LEVELS = [0.05, 0.10, 0.20]
CACHE_RATIOS = [0.25, 0.50, 0.75]
SENSITIVE = {
    "adult": {"race", "sex"},
    "compas": {"race", "sex"},
    # German Credit uses numeric column identifiers; column 12 is age.
    "german": {"12"},
    "bank": {"age"},
}


def ci95(values):
    arr = np.asarray(values, dtype=float)
    if len(arr) <= 1:
        return 0.0
    return float(1.96 * arr.std(ddof=1) / np.sqrt(len(arr)))


def fmt(values, scale=100.0, digits=1):
    arr = np.asarray(values, dtype=float) * scale
    return f"{arr.mean():.{digits}f} +/- {ci95(arr):.{digits}f}"


def parse_csv(value, cast):
    return [cast(v.strip()) for v in value.split(",") if v.strip()]


def load_raw_dataset(name, temporal_full_bank=False):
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
        source = "bank-full.csv" if temporal_full_bank else "bank.csv"
        df = pd.read_csv(f"{DATA_ROOT}/bank/{source}", sep=";")
        X = df.drop("y", axis=1)
        y = (df["y"] == "yes").astype(int).to_numpy()
        cat_cols = [c for c in X.columns if X[c].dtype == "object"]
        cont_cols = [c for c in X.columns if X[c].dtype != "object"]
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return X, y, list(cont_cols), list(cat_cols)


def preprocess_dataset(name, temporal_full_bank=False):
    X_raw, y, cont_cols, cat_cols = load_raw_dataset(name, temporal_full_bank)
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), cont_cols),
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), cat_cols),
        ]
    )
    X = preprocessor.fit_transform(X_raw)

    units = []
    for j, col in enumerate(cont_cols):
        units.append({
            "name": str(col),
            "kind": "continuous",
            "indices": [j],
            "mutable": str(col) not in SENSITIVE.get(name, set()),
        })

    cat_encoder = preprocessor.named_transformers_["cat"]
    start = len(cont_cols)
    for col, cats in zip(cat_cols, cat_encoder.categories_):
        width = len(cats)
        units.append({
            "name": str(col),
            "kind": "categorical",
            "indices": list(range(start, start + width)),
            "mutable": str(col) not in SENSITIVE.get(name, set()),
        })
        start += width

    return X, y, units, len(cont_cols)


def simulate_covariate_shift(X, drift_ratio, num_cont, rng, mode="single"):
    X_drift = X.copy()
    mask = rng.rand(X.shape[0]) < drift_ratio
    n_drift = int(mask.sum())
    if n_drift == 0 or num_cont == 0:
        return X_drift
    if mode == "single":
        feat = int(rng.choice(num_cont))
        X_drift[mask, feat] += rng.normal(3.0, 1.0, size=n_drift)
    elif mode == "multi":
        X_drift[mask, :num_cont] += rng.normal(1.0, 0.5, size=(n_drift, num_cont))
    else:
        raise ValueError(mode)
    return X_drift


def unit_distance(a, b, unit):
    idx = unit["indices"]
    return float(np.abs(a[idx] - b[idx]).sum())


def generate_group_safe_cfs(X, y_pred, model, units, n_cfs, rng):
    neg_idx = np.where(y_pred == 0)[0]
    pos_idx = np.where(y_pred == 1)[0]
    if len(neg_idx) == 0 or len(pos_idx) == 0:
        return np.empty((0, X.shape[1])), [], [], np.empty((0, X.shape[1]))
    if n_cfs and len(neg_idx) > n_cfs:
        neg_idx = rng.choice(neg_idx, n_cfs, replace=False)

    mutable_units = [u for u in units if u["mutable"]]
    X_pos = X[pos_idx]
    cfs, costs, sparsities, originals = [], [], [], []
    for idx in neg_idx:
        x_neg = X[idx]
        dists = np.sum(np.abs(X_pos - x_neg), axis=1)
        best_pos = X_pos[np.argmin(dists)]
        ranked = sorted(
            mutable_units,
            key=lambda u: unit_distance(x_neg, best_pos, u),
            reverse=True,
        )

        x_cf = x_neg.copy()
        changed = 0
        for unit in ranked:
            idxs = unit["indices"]
            if np.allclose(x_cf[idxs], best_pos[idxs], atol=1e-8):
                continue
            x_cf[idxs] = best_pos[idxs]
            changed += 1
            if model.predict([x_cf])[0] == 1:
                break
        if model.predict([x_cf])[0] == 1:
            cfs.append(x_cf)
            originals.append(x_neg)
            costs.append(float(np.abs(x_cf - x_neg).sum()))
            sparsities.append(float(1.0 - changed / max(1, len(units))))

    return np.asarray(cfs), costs, sparsities, np.asarray(originals)


def check_one_hot_validity(cfs, originals, units):
    if len(cfs) == 0:
        return {
            "one_hot_valid_rate": np.nan,
            "protected_change_rate": np.nan,
            "immutable_units": 0,
            "actionable_units": 0,
        }
    one_hot_flags = []
    protected_flags = []
    protected_units = [u for u in units if not u["mutable"]]
    actionable_units = [u for u in units if u["mutable"]]
    cat_units = [u for u in units if u["kind"] == "categorical"]
    for cf, orig in zip(cfs, originals):
        valid = True
        for unit in cat_units:
            vals = cf[unit["indices"]]
            valid = valid and np.isclose(vals.sum(), 1.0, atol=1e-6) and np.all((vals >= -1e-6) & (vals <= 1.0 + 1e-6))
        one_hot_flags.append(valid)
        changed_protected = any(
            not np.allclose(cf[u["indices"]], orig[u["indices"]], atol=1e-8)
            for u in protected_units
        )
        protected_flags.append(changed_protected)
    return {
        "one_hot_valid_rate": float(np.mean(one_hot_flags)),
        "protected_change_rate": float(np.mean(protected_flags)),
        "immutable_units": len(protected_units),
        "actionable_units": len(actionable_units),
    }


def make_tree(seed):
    return DecisionTreeClassifier(max_depth=5, random_state=seed)


def make_learner(name, seed):
    if name == "CART":
        return make_tree(seed)
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=80,
            max_depth=6,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=1,
        )
    if name == "HistGradientBoosting":
        return HistGradientBoostingClassifier(
            max_iter=80,
            max_leaf_nodes=31,
            learning_rate=0.08,
            random_state=seed,
        )
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=500, solver="lbfgs", random_state=seed)
    raise ValueError(name)


def predict_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        raw = model.decision_function(X)
        return 1.0 / (1.0 + np.exp(-raw))
    return model.predict(X)


def metric_block(model, X_test, y_test):
    pred = model.predict(X_test)
    scores = predict_scores(model, X_test)
    out = {
        "acc": float(accuracy_score(y_test, pred)),
        "balanced_acc": float(balanced_accuracy_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
    }
    if len(np.unique(y_test)) == 2:
        out["auc"] = float(roc_auc_score(y_test, scores))
    else:
        out["auc"] = np.nan
    return out


def fit_with_cache(model, X_base, y_base, cfs=None, cache_weight=1.0):
    if cfs is None or len(cfs) == 0:
        model.fit(X_base, y_base)
        return model
    X_aug = np.vstack([X_base, cfs])
    y_aug = np.concatenate([y_base, np.ones(len(cfs), dtype=int)])
    sw = np.ones(len(X_aug))
    sw[-len(cfs):] = cache_weight
    model.fit(X_aug, y_aug, sample_weight=sw)
    return model


def split_experiment_state(dataset, seed, n_cfs):
    rng = np.random.RandomState(seed)
    X, y, units, num_cont = preprocess_dataset(dataset)
    X1, X2, y1, y2 = train_test_split(X, y, test_size=0.5, random_state=seed, stratify=y)
    X2_drift = simulate_covariate_shift(X2, 0.3, num_cont, rng, mode="single")
    X2_train, X_test, y2_train, y_test = train_test_split(
        X2_drift, y2, test_size=0.5, random_state=seed + 100, stratify=y2
    )

    tree1 = make_tree(seed)
    tree1.fit(X1, y1)
    cfs, costs, sparsities, originals = generate_group_safe_cfs(
        X1, tree1.predict(X1), tree1, units, n_cfs, rng
    )
    X_base = np.vstack([X1, X2_train])
    y_base = np.concatenate([y1, y2_train])
    return {
        "rng": rng,
        "X": X,
        "y": y,
        "units": units,
        "num_cont": num_cont,
        "X1": X1,
        "y1": y1,
        "X2_train": X2_train,
        "y2_train": y2_train,
        "X_test": X_test,
        "y_test": y_test,
        "X_base": X_base,
        "y_base": y_base,
        "tree1": tree1,
        "cfs": cfs,
        "cf_costs": costs,
        "cf_sparsities": sparsities,
        "cf_originals": originals,
    }


def row_for_model(prefix, dataset, seed, model_name, model, cfs, X_test, y_test, elapsed):
    metrics = metric_block(model, X_test, y_test)
    row = {
        "family": prefix,
        "dataset": dataset,
        "seed": int(seed),
        "model": model_name,
        "retention": float(np.mean(model.predict(cfs) == 1)) if len(cfs) else np.nan,
        "training_time_sec": float(elapsed),
        "tree_leaves": int(model.get_n_leaves()) if hasattr(model, "get_n_leaves") else np.nan,
    }
    row.update(metrics)
    return row


def run_baseline_and_multi(dataset, seed, n_cfs, weight):
    state = split_experiment_state(dataset, seed, n_cfs)
    X_base, y_base = state["X_base"], state["y_base"]
    cfs = state["cfs"]
    X_test, y_test = state["X_test"], state["y_test"]
    rng = state["rng"]
    rows = []

    pos_pool = X_base[y_base == 1]
    if len(pos_pool) and len(cfs):
        sampled_pos = pos_pool[rng.choice(len(pos_pool), len(cfs), replace=True)]
    else:
        sampled_pos = np.empty((0, X_base.shape[1]))

    configs = [
        ("B0 Standard Retrain", None, 1.0),
        ("B1 Unweighted Cache", cfs, 1.0),
        ("B2 Weight-Matched Positive Oversampling", sampled_pos, weight),
        ("RRWR W=5", cfs, weight),
    ]
    for label, cache, w in configs:
        model = make_tree(seed)
        t0 = time.perf_counter()
        fit_with_cache(model, X_base, y_base, cache, w)
        rows.append(row_for_model("baseline_split", dataset, seed, label, model, cfs, X_test, y_test, time.perf_counter() - t0))

    for learner in ["CART", "RandomForest", "HistGradientBoosting", "LogisticRegression"]:
        for label, cache, w in [("B0 Standard Retrain", None, 1.0), ("RRWR W=5", cfs, weight)]:
            model = make_learner(learner, seed)
            t0 = time.perf_counter()
            fit_with_cache(model, X_base, y_base, cache, w)
            row = row_for_model("multi_learner", dataset, seed, label, model, cfs, X_test, y_test, time.perf_counter() - t0)
            row["learner"] = learner
            rows.append(row)

    validity = check_one_hot_validity(cfs, state["cf_originals"], state["units"])
    validity.update({
        "family": "actionability_validity",
        "dataset": dataset,
        "seed": int(seed),
        "num_cfs": int(len(cfs)),
        "avg_cf_cost": float(np.mean(state["cf_costs"])) if state["cf_costs"] else np.nan,
        "avg_cf_sparsity": float(np.mean(state["cf_sparsities"])) if state["cf_sparsities"] else np.nan,
        "immutable_features": ",".join([u["name"] for u in state["units"] if not u["mutable"]]),
        "actionable_features": ",".join([u["name"] for u in state["units"] if u["mutable"]]),
    })
    rows.append(validity)
    return rows


def run_holdout_future_label(dataset, seed, n_cfs, weight):
    state = split_experiment_state(dataset, seed, n_cfs)
    rng = state["rng"]
    cfs = state["cfs"]
    rows = []
    if len(cfs) < 5:
        return rows

    X_base, y_base = state["X_base"], state["y_base"]
    X_test, y_test = state["X_test"], state["y_test"]
    order = rng.permutation(len(cfs))
    for ratio in CACHE_RATIOS:
        n_train = max(1, int(round(len(cfs) * ratio)))
        train_idx = order[:n_train]
        hold_idx = order[n_train:]
        c_train = cfs[train_idx]
        c_hold = cfs[hold_idx] if len(hold_idx) else np.empty((0, cfs.shape[1]))
        model = make_tree(seed)
        t0 = time.perf_counter()
        fit_with_cache(model, X_base, y_base, c_train, weight)
        metrics = metric_block(model, X_test, y_test)
        row = {
            "family": "cache_holdout",
            "dataset": dataset,
            "seed": int(seed),
            "cache_ratio": float(ratio),
            "ret_train": float(np.mean(model.predict(c_train) == 1)),
            "ret_holdout": float(np.mean(model.predict(c_hold) == 1)) if len(c_hold) else np.nan,
            "training_time_sec": float(time.perf_counter() - t0),
        }
        row.update(metrics)
        rows.append(row)

    base = make_tree(seed)
    base.fit(X_base, y_base)
    rrwr = make_tree(seed)
    fit_with_cache(rrwr, X_base, y_base, cfs, weight)
    future_cfs, _, _, _ = generate_group_safe_cfs(
        state["X2_train"], state["tree1"].predict(state["X2_train"]),
        state["tree1"], state["units"], n_cfs, rng
    )
    rows.append({
        "family": "future_cache",
        "dataset": dataset,
        "seed": int(seed),
        "num_future_cfs": int(len(future_cfs)),
        "future_valid_base": float(np.mean(base.predict(future_cfs) == 1)) if len(future_cfs) else np.nan,
        "future_valid_rrwr": float(np.mean(rrwr.predict(future_cfs) == 1)) if len(future_cfs) else np.nan,
        "acc_base": metric_block(base, X_test, y_test)["acc"],
        "acc_rrwr": metric_block(rrwr, X_test, y_test)["acc"],
        "balanced_acc_base": metric_block(base, X_test, y_test)["balanced_acc"],
        "balanced_acc_rrwr": metric_block(rrwr, X_test, y_test)["balanced_acc"],
        "auc_base": metric_block(base, X_test, y_test)["auc"],
        "auc_rrwr": metric_block(rrwr, X_test, y_test)["auc"],
    })

    boundary_scores_train = np.abs(predict_scores(state["tree1"], state["X2_train"]) - 0.5)
    boundary_scores_test = np.abs(predict_scores(state["tree1"], state["X_test"]) - 0.5)
    for level in LABEL_DRIFT_LEVELS:
        y_train_ld = state["y2_train"].copy()
        y_test_ld = state["y_test"].copy()
        n_train_flip = max(1, int(round(level * len(y_train_ld))))
        n_test_flip = max(1, int(round(level * len(y_test_ld))))
        y_train_ld[np.argsort(boundary_scores_train)[:n_train_flip]] ^= 1
        y_test_ld[np.argsort(boundary_scores_test)[:n_test_flip]] ^= 1
        y_base_ld = np.concatenate([state["y1"], y_train_ld])

        base_ld = make_tree(seed)
        base_ld.fit(X_base, y_base_ld)
        rrwr_ld = make_tree(seed)
        fit_with_cache(rrwr_ld, X_base, y_base_ld, cfs, weight)

        nn = NearestNeighbors(n_neighbors=min(7, len(state["X2_train"])))
        nn.fit(state["X2_train"])
        neigh = nn.kneighbors(cfs, return_distance=False)
        conflict = (y_train_ld[neigh].mean(axis=1) < 0.5).mean()
        m_base = metric_block(base_ld, X_test, y_test_ld)
        m_rrwr = metric_block(rrwr_ld, X_test, y_test_ld)
        rows.append({
            "family": "label_drift",
            "dataset": dataset,
            "seed": int(seed),
            "label_flip_rate": float(level),
            "conflict_rate": float(conflict),
            "ret_base": float(np.mean(base_ld.predict(cfs) == 1)),
            "ret_rrwr": float(np.mean(rrwr_ld.predict(cfs) == 1)),
            "acc_base": m_base["acc"],
            "acc_rrwr": m_rrwr["acc"],
            "balanced_acc_base": m_base["balanced_acc"],
            "balanced_acc_rrwr": m_rrwr["balanced_acc"],
            "auc_base": m_base["auc"],
            "auc_rrwr": m_rrwr["auc"],
        })
    return rows


def run_temporal_bank(seed, n_cfs, weight):
    rng = np.random.RandomState(seed)
    X, y, units, _ = preprocess_dataset("bank", temporal_full_bank=True)
    half = len(y) // 2
    X1, y1 = X[:half], y[:half]
    X2, y2 = X[half:], y[half:]
    split = int(0.8 * len(y2))
    X2_train, y2_train = X2[:split], y2[:split]
    X_test, y_test = X2[split:], y2[split:]

    tree1 = make_tree(seed)
    tree1.fit(X1, y1)
    cfs, _, _, _ = generate_group_safe_cfs(X1, tree1.predict(X1), tree1, units, n_cfs, rng)
    X_base = np.vstack([X1, X2_train])
    y_base = np.concatenate([y1, y2_train])

    base = make_tree(seed)
    base.fit(X_base, y_base)
    rrwr = make_tree(seed)
    fit_with_cache(rrwr, X_base, y_base, cfs, weight)
    majority = int(np.bincount(y2_train).argmax())
    majority_pred = np.full_like(y_test, majority)
    base_m = metric_block(base, X_test, y_test)
    rrwr_m = metric_block(rrwr, X_test, y_test)
    return [{
        "family": "bank_temporal_diagnostics",
        "dataset": "bank_full_temporal",
        "seed": int(seed),
        "d1_positive_rate": float(y1.mean()),
        "d2_train_positive_rate": float(y2_train.mean()),
        "d2_test_positive_rate": float(y_test.mean()),
        "majority_accuracy": float(accuracy_score(y_test, majority_pred)),
        "ret_base": float(np.mean(base.predict(cfs) == 1)) if len(cfs) else np.nan,
        "ret_rrwr": float(np.mean(rrwr.predict(cfs) == 1)) if len(cfs) else np.nan,
        "acc_base": base_m["acc"],
        "acc_rrwr": rrwr_m["acc"],
        "balanced_acc_base": base_m["balanced_acc"],
        "balanced_acc_rrwr": rrwr_m["balanced_acc"],
        "auc_base": base_m["auc"],
        "auc_rrwr": rrwr_m["auc"],
        "f1_base": base_m["f1"],
        "f1_rrwr": rrwr_m["f1"],
        "precision_base": base_m["precision"],
        "precision_rrwr": rrwr_m["precision"],
        "recall_base": base_m["recall"],
        "recall_rrwr": rrwr_m["recall"],
        "num_cfs": int(len(cfs)),
    }]


def aggregate_tables(raw, out_dir):
    df = pd.DataFrame(raw)
    df.to_json(out_dir / "raw_reviewer_metrics.jsonl", orient="records", lines=True)

    def subset(family):
        return df[df["family"] == family].copy()

    base_rows = []
    for (dataset, model), g in subset("baseline_split").groupby(["dataset", "model"]):
        base_rows.append({
            "Dataset": DATASET_LABELS[dataset],
            "Baseline": model,
            "N": len(g),
            "Retention (%)": fmt(g["retention"]),
            "Accuracy (%)": fmt(g["acc"]),
            "Balanced Acc. (%)": fmt(g["balanced_acc"]),
            "AUC (%)": fmt(g["auc"]),
            "F1 (%)": fmt(g["f1"]),
            "Train Time (s)": fmt(g["training_time_sec"], 1.0, 3),
            "Leaves": fmt(g["tree_leaves"], 1.0, 1),
        })
    pd.DataFrame(base_rows).to_csv(out_dir / "baseline_split_summary.csv", index=False)

    hold_rows = []
    for (dataset, ratio), g in subset("cache_holdout").groupby(["dataset", "cache_ratio"]):
        hold_rows.append({
            "Dataset": DATASET_LABELS[dataset],
            "Cache Ratio": ratio,
            "N": len(g),
            "Ret Train (%)": fmt(g["ret_train"]),
            "Ret Holdout (%)": fmt(g["ret_holdout"]),
            "Accuracy (%)": fmt(g["acc"]),
            "Balanced Acc. (%)": fmt(g["balanced_acc"]),
            "AUC (%)": fmt(g["auc"]),
        })
    pd.DataFrame(hold_rows).to_csv(out_dir / "cache_holdout_summary.csv", index=False)

    future_rows = []
    for dataset, g in subset("future_cache").groupby("dataset"):
        future_rows.append({
            "Dataset": DATASET_LABELS[dataset],
            "N": len(g),
            "Future Valid Base (%)": fmt(g["future_valid_base"]),
            "Future Valid RRWR (%)": fmt(g["future_valid_rrwr"]),
            "Delta Future Valid (pp)": f"{((g['future_valid_rrwr'] - g['future_valid_base']) * 100).mean():+.1f}",
            "Acc Base (%)": fmt(g["acc_base"]),
            "Acc RRWR (%)": fmt(g["acc_rrwr"]),
            "AUC Base (%)": fmt(g["auc_base"]),
            "AUC RRWR (%)": fmt(g["auc_rrwr"]),
        })
    pd.DataFrame(future_rows).to_csv(out_dir / "future_cache_summary.csv", index=False)

    label_rows = []
    for (dataset, level), g in subset("label_drift").groupby(["dataset", "label_flip_rate"]):
        label_rows.append({
            "Dataset": DATASET_LABELS[dataset],
            "Label Flip Rate": level,
            "N": len(g),
            "Conflict Rate (%)": fmt(g["conflict_rate"]),
            "Ret Base (%)": fmt(g["ret_base"]),
            "Ret RRWR (%)": fmt(g["ret_rrwr"]),
            "Acc Base (%)": fmt(g["acc_base"]),
            "Acc RRWR (%)": fmt(g["acc_rrwr"]),
            "Balanced Acc. Base (%)": fmt(g["balanced_acc_base"]),
            "Balanced Acc. RRWR (%)": fmt(g["balanced_acc_rrwr"]),
        })
    pd.DataFrame(label_rows).to_csv(out_dir / "label_drift_summary.csv", index=False)

    learner_rows = []
    for (dataset, learner, model), g in subset("multi_learner").groupby(["dataset", "learner", "model"]):
        learner_rows.append({
            "Dataset": DATASET_LABELS[dataset],
            "Learner": learner,
            "Model": model,
            "N": len(g),
            "Retention (%)": fmt(g["retention"]),
            "Accuracy (%)": fmt(g["acc"]),
            "AUC (%)": fmt(g["auc"]),
            "Train Time (s)": fmt(g["training_time_sec"], 1.0, 3),
        })
    pd.DataFrame(learner_rows).to_csv(out_dir / "multi_learner_summary.csv", index=False)

    temporal = subset("bank_temporal_diagnostics")
    temporal_rows = []
    for dataset, g in temporal.groupby("dataset"):
        temporal_rows.append({
            "Dataset": "Bank Marketing full temporal",
            "N": len(g),
            "D1 Positive Rate (%)": fmt(g["d1_positive_rate"]),
            "D2 Train Positive Rate (%)": fmt(g["d2_train_positive_rate"]),
            "D2 Test Positive Rate (%)": fmt(g["d2_test_positive_rate"]),
            "Majority Accuracy (%)": fmt(g["majority_accuracy"]),
            "Ret Base (%)": fmt(g["ret_base"]),
            "Ret RRWR (%)": fmt(g["ret_rrwr"]),
            "Acc Base (%)": fmt(g["acc_base"]),
            "Acc RRWR (%)": fmt(g["acc_rrwr"]),
            "Balanced Acc. Base (%)": fmt(g["balanced_acc_base"]),
            "Balanced Acc. RRWR (%)": fmt(g["balanced_acc_rrwr"]),
            "AUC Base (%)": fmt(g["auc_base"]),
            "AUC RRWR (%)": fmt(g["auc_rrwr"]),
            "F1 Base (%)": fmt(g["f1_base"]),
            "F1 RRWR (%)": fmt(g["f1_rrwr"]),
        })
    pd.DataFrame(temporal_rows).to_csv(out_dir / "bank_temporal_diagnostics_summary.csv", index=False)

    validity_rows = []
    for dataset, g in subset("actionability_validity").groupby("dataset"):
        first = g.iloc[0]
        validity_rows.append({
            "Dataset": DATASET_LABELS[dataset],
            "N": len(g),
            "Immutable Features": first["immutable_features"],
            "Actionable Features": first["actionable_features"],
            "One-Hot Valid CFs (%)": fmt(g["one_hot_valid_rate"]),
            "Protected-Feature Changes (%)": fmt(g["protected_change_rate"]),
            "Average Cache Size": fmt(g["num_cfs"], 1.0, 1),
        })
    pd.DataFrame(validity_rows).to_csv(out_dir / "actionability_validity_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/reviewer")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--seeds", default="42,43,44,45,46,47,48,49,50,51")
    parser.add_argument("--n-cfs", type=int, default=300)
    parser.add_argument("--weight", type=float, default=5.0)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()

    out_dir = Path(args.run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = parse_csv(args.datasets, str)
    seeds = parse_csv(args.seeds, int)
    jobs = []
    for dataset, seed in itertools.product(datasets, seeds):
        jobs.append(("baseline", dataset, seed))
        jobs.append(("stress", dataset, seed))
    for seed in seeds:
        jobs.append(("temporal", "bank", seed))

    raw = []
    if args.jobs <= 1:
        iterator = tqdm(jobs, desc="Reviewer experiments")
        for family, dataset, seed in iterator:
            if family == "baseline":
                raw.extend(run_baseline_and_multi(dataset, seed, args.n_cfs, args.weight))
            elif family == "stress":
                raw.extend(run_holdout_future_label(dataset, seed, args.n_cfs, args.weight))
            elif family == "temporal":
                raw.extend(run_temporal_bank(seed, args.n_cfs, args.weight))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futures = []
            for family, dataset, seed in jobs:
                if family == "baseline":
                    futures.append(ex.submit(run_baseline_and_multi, dataset, seed, args.n_cfs, args.weight))
                elif family == "stress":
                    futures.append(ex.submit(run_holdout_future_label, dataset, seed, args.n_cfs, args.weight))
                else:
                    futures.append(ex.submit(run_temporal_bank, seed, args.n_cfs, args.weight))
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Reviewer experiments"):
                raw.extend(fut.result())

    aggregate_tables(raw, out_dir)
    print(f"[OK] wrote {len(raw)} raw rows and summaries to {out_dir}")


if __name__ == "__main__":
    main()
