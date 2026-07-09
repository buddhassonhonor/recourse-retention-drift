import os
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from pathlib import Path

DATA_ROOT = "data"

def load_dataset(name):
    if name == "adult":
        cols = ['age', 'workclass', 'fnlwgt', 'education', 'education-num', 'marital-status', 
                'occupation', 'relationship', 'race', 'sex', 'capital-gain', 'capital-loss', 
                'hours-per-week', 'native-country', 'income']
        df = pd.read_csv(f"{DATA_ROOT}/adult/adult.data", header=None, names=cols, na_values=" ?").dropna()
        X = df.drop('income', axis=1)
        y = (df['income'] == ' >50K').astype(int)
    elif name == "compas":
        df = pd.read_csv(f"{DATA_ROOT}/compas/compas-scores-two-years.csv")
        cols = ['age', 'c_charge_degree', 'race', 'age_cat', 'score_text', 'sex', 'priors_count', 
                'days_b_screening_arrest', 'decile_score', 'is_recid', 'two_year_recid']
        df = df[cols].dropna()
        X = df.drop(['is_recid', 'two_year_recid', 'score_text', 'decile_score'], axis=1)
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
        raise ValueError("Unknown dataset")

    for col in X.columns:
        if X[col].dtype == 'object':
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    return X, y.values

def generate_cfs(X, y_pred, tree, n_cfs=None, rng=None):
    neg_idx = np.where(y_pred == 0)[0]
    pos_idx = np.where(y_pred == 1)[0]
    
    if len(neg_idx) == 0 or len(pos_idx) == 0:
        return np.array([])
        
    if n_cfs and len(neg_idx) > n_cfs:
        neg_idx = rng.choice(neg_idx, n_cfs, replace=False)
        
    cfs = []
    for idx in neg_idx:
        x_neg = X[idx]
        dists = np.sum((X[pos_idx] - x_neg)**2, axis=1)
        best_pos_idx = pos_idx[np.argmin(dists)]
        x_pos = X[best_pos_idx]
        
        cf = x_neg + 0.9 * (x_pos - x_neg)
        if tree.predict([cf])[0] == 1:
            cfs.append(cf)
            
    return np.array(cfs)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--dataset", required=True, choices=["adult", "compas", "german", "bank"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--drift-ratio", type=float, default=0.3)
    parser.add_argument("--cf-weight", type=float, default=10.0)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "artifacts").mkdir(exist_ok=True)
    
    rng = np.random.RandomState(args.seed)
    X, y = load_dataset(args.dataset)
    X1, X2, y1, y2 = train_test_split(X, y, test_size=0.5, random_state=args.seed)
    
    drift_mask = rng.rand(X2.shape[0]) < args.drift_ratio
    X2_drift = X2.copy()
    drift_feature = rng.choice(X2.shape[1])
    X2_drift[drift_mask, drift_feature] += rng.normal(3.0, 1.0, size=np.sum(drift_mask))
    
    # Train Tree 1 on Batch 1
    tree1 = DecisionTreeClassifier(max_depth=5, random_state=args.seed)
    tree1.fit(X1, y1)
    
    preds1 = tree1.predict(X1)
    cfs = generate_cfs(X1, preds1, tree1, n_cfs=500, rng=rng)
    
    if len(cfs) == 0:
        return

    # Baseline 1: Unconstrained Retraining
    X_train_base = np.vstack([X1, X2_drift])
    y_train_base = np.concatenate([y1, y2])
    tree_base = DecisionTreeClassifier(max_depth=5, random_state=args.seed)
    tree_base.fit(X_train_base, y_train_base)
    
    # Treatment: Constrained Retraining
    X_train_treat = np.vstack([X_train_base, cfs])
    y_train_treat = np.concatenate([y_train_base, np.ones(len(cfs))])
    weights = np.ones(len(X_train_treat))
    weights[-len(cfs):] = args.cf_weight
    
    tree_treat = DecisionTreeClassifier(max_depth=5, random_state=args.seed)
    tree_treat.fit(X_train_treat, y_train_treat, sample_weight=weights)
    
    # Evaluate Invalidation Rate
    baseline_cf_preds = tree_base.predict(cfs)
    treat_cf_preds = tree_treat.predict(cfs)
    
    baseline_inval_rate = np.mean(baseline_cf_preds == 0)
    treat_inval_rate = np.mean(treat_cf_preds == 0)
    
    # Evaluate Accuracy
    X_test, _, y_test, _ = train_test_split(X2_drift, y2, test_size=0.5, random_state=args.seed + 1)
    
    acc_no_retrain = accuracy_score(y_test, tree1.predict(X_test))
    acc_base = accuracy_score(y_test, tree_base.predict(X_test))
    acc_treat = accuracy_score(y_test, tree_treat.predict(X_test))
    
    row = {
        "dataset": args.dataset,
        "seed": args.seed,
        "drift_ratio": float(args.drift_ratio),
        "cf_weight": float(args.cf_weight),
        "inval_baseline": float(baseline_inval_rate),
        "inval_treatment": float(treat_inval_rate),
        "acc_no_retrain": float(acc_no_retrain),
        "acc_baseline": float(acc_base),
        "acc_treatment": float(acc_treat),
        "num_cfs": len(cfs)
    }
    
    with (run_dir / "metrics_expanded.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")

if __name__ == "__main__":
    main()
