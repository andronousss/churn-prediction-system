"""Follow-up experiments for the paper (run after run_experiments.py).

E1  Seed baseline: how much does ONE model's SHAP ranking change when only its random
    seed changes? This is the reference level for between-model disagreement.
E2  De-duplication: retrain every model without near-duplicate features
    (for each group of numeric features with |Spearman| >= 0.8 only the first is kept)
    and measure accuracy and agreement again.
E3  Local agreement: for each explained subscriber, do two models (or two seeds of one
    model) name the same top-3 churn reasons?

Uses the first 5 folds of the main protocol (repeat 1 of the 3 x 5-fold CV) and
seeds 0, 1, 2 for every model. Usage (from the repository root):
    python experiments/paper/run_extensions.py
Writes results/ext_metrics.csv, results/ext_global_agreement.csv,
results/ext_local_agreement.csv.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier
from scipy.stats import kendalltau, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from xgboost import XGBClassifier

from datasets import DATASETS
from run_experiments import N_REPEATS, N_SPLITS, SEED, SHAP_ROWS, encoded_to_original, make_encoder

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = [0, 1, 2]
N_FOLDS = 5  # first repeat only
TOP_LOCAL = 3
TOP_K = 5
CORR_THRESHOLD = 0.8


def make_model(name: str, seed: int):
    """Same hyper-parameters as run_experiments.py, but with a chosen seed."""
    if name == "LR":
        return LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
    if name == "RF":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="logloss", n_jobs=4, random_state=seed)
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=4,
                              random_state=seed)
    if name == "CatBoost":
        return CatBoostClassifier(iterations=600, learning_rate=0.05, depth=6, verbose=0,
                                  thread_count=4, random_seed=seed, allow_writing_files=False)
    raise ValueError(name)


MODELS = ["LR", "RF", "XGBoost", "LightGBM", "CatBoost"]


def duplicates_to_drop(X: pd.DataFrame, categorical: list[str]) -> list[str]:
    """In every group of numeric features linked by |Spearman| >= threshold keep the first one."""
    numeric = [c for c in X.columns if c not in categorical]
    rho = np.abs(spearmanr(X[numeric]).statistic)
    drop = set()
    for i, j in combinations(range(len(numeric)), 2):
        if rho[i, j] >= CORR_THRESHOLD and numeric[i] not in drop:
            drop.add(numeric[j])
    return sorted(drop)


def fit_explain(name, seed, X_tr, y_tr, X_te, y_te, categorical, idx):
    """Fit one model; return metrics and a (rows x original features) matrix of |SHAP|."""
    features = list(X_tr.columns)
    if name == "CatBoost":
        cat_idx = [features.index(c) for c in categorical]
        model = make_model(name, seed).fit(X_tr, y_tr, cat_features=cat_idx)
        p = model.predict_proba(X_te)[:, 1]
        sv = model.get_feature_importance(Pool(X_te.iloc[idx], cat_features=cat_idx),
                                          type="ShapValues")[:, :-1]
        owners = features
    else:
        enc = make_encoder(X_tr, categorical, scale=(name == "LR"))
        Z_tr, Z_te = enc.fit_transform(X_tr), enc.transform(X_te)
        model = make_model(name, seed).fit(Z_tr, y_tr)
        p = model.predict_proba(Z_te)[:, 1]
        if name == "LR":
            bg = Z_tr[np.random.default_rng(seed).choice(len(Z_tr), size=min(500, len(Z_tr)), replace=False)]
            sv = shap.LinearExplainer(model, bg).shap_values(Z_te[idx])
        else:
            sv = shap.TreeExplainer(model).shap_values(Z_te[idx])
            if isinstance(sv, list):
                sv = sv[1]
            if sv.ndim == 3:
                sv = sv[:, :, 1]
        owners = encoded_to_original(enc, categorical, X_tr)
    # signed SHAP of one-hot columns of the same feature are summed, then the absolute value is taken
    per_row = pd.DataFrame(sv, columns=owners).T.groupby(level=0).sum().T.reindex(columns=features)
    y = y_te.to_numpy()
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}, per_row.abs()


def global_importance(m: pd.DataFrame) -> pd.Series:
    g = m.mean(axis=0)
    return g / g.sum()


def jaccard_top(a: pd.Series, b: pd.Series, k: int) -> float:
    ta, tb = set(a.nlargest(k).index), set(b.nlargest(k).index)
    return len(ta & tb) / len(ta | tb)


def local_jaccard(a: pd.DataFrame, b: pd.DataFrame, k: int = TOP_LOCAL) -> float:
    """Mean over subscribers of the Jaccard overlap of their top-k reasons."""
    ra = np.argsort(-a.to_numpy(), axis=1)[:, :k]
    rb = np.argsort(-b.to_numpy(), axis=1)[:, :k]
    vals = [len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(ra, rb)]
    return float(np.mean(vals))


def main():
    metric_rows, glob_rows, loc_rows = [], [], []
    for ds_name, loader in DATASETS.items():
        X_full, y, categorical_full = loader()
        dropped = duplicates_to_drop(X_full, categorical_full)
        print(f"{ds_name}: duplicates dropped in 'dedup' variant: {dropped}", flush=True)
        cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
        folds = list(cv.split(X_full, y))[:N_FOLDS]
        for variant in ["full", "dedup"]:
            X = X_full.drop(columns=dropped) if variant == "dedup" else X_full
            categorical = [c for c in categorical_full if c in X.columns]
            for fold, (tr, te) in enumerate(folds):
                idx = np.random.default_rng(SEED + fold).choice(len(te), size=min(SHAP_ROWS, len(te)),
                                                                 replace=False)
                mats = {}
                for name in MODELS:
                    for seed in ([0] if name == "LR" else SEEDS):  # LR has no randomness
                        m, mat = fit_explain(name, seed, X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te],
                                             categorical, idx)
                        mats[(name, seed)] = mat
                        metric_rows.append({"dataset": ds_name, "variant": variant, "fold": fold,
                                            "model": name, "seed": seed, **m})
                print(f"{ds_name} {variant} fold {fold} done", flush=True)
                # pairs: same model with different seeds, and different models with the same seed
                pairs = [((n, s1), (n, s2), "seed") for n in MODELS if n != "LR"
                         for s1, s2 in combinations(SEEDS, 2)]
                pairs += [((a, 0), (b, 0), "model") for a, b in combinations(MODELS, 2)]
                for (a, sa), (b, sb), kind in pairs:
                    ga, gb = global_importance(mats[(a, sa)]), global_importance(mats[(b, sb)])
                    base = {"dataset": ds_name, "variant": variant, "fold": fold, "kind": kind,
                            "model_a": a, "seed_a": sa, "model_b": b, "seed_b": sb}
                    glob_rows.append({**base, "kendall_tau": kendalltau(ga, gb).statistic,
                                      "top5_jaccard": jaccard_top(ga, gb, TOP_K)})
                    loc_rows.append({**base, "top3_local_jaccard": local_jaccard(mats[(a, sa)], mats[(b, sb)])})
    pd.DataFrame(metric_rows).to_csv(RESULTS / "ext_metrics.csv", index=False)
    pd.DataFrame(glob_rows).to_csv(RESULTS / "ext_global_agreement.csv", index=False)
    pd.DataFrame(loc_rows).to_csv(RESULTS / "ext_local_agreement.csv", index=False)
    print("Saved extension results")


if __name__ == "__main__":
    main()
