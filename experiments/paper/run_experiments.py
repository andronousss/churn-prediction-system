"""Run the paper experiment: 5 models x 2 datasets x repeated 5-fold CV.

For every fold we record
  1) prediction quality on the held-out fold (ROC-AUC, PR-AUC, Brier, top-decile lift);
  2) SHAP feature importance (mean |SHAP| per ORIGINAL feature) on the held-out fold.

Usage (from the repository root):
    python experiments/paper/run_experiments.py
Results are written to experiments/paper/results/.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from datasets import DATASETS

SEED = 42
N_SPLITS, N_REPEATS = 5, 3
SHAP_ROWS = 400  # held-out rows explained per fold (keeps SHAP fast)
RESULTS = Path(__file__).resolve().parent / "results"

# Fixed, moderate hyper-parameters, identical for both datasets (no per-dataset tuning).
MODELS = {
    "LR": lambda: LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"),
    "RF": lambda: RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
        n_jobs=-1, random_state=SEED),
    "XGBoost": lambda: XGBClassifier(
        n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8,
        colsample_bytree=0.8, eval_metric="logloss", n_jobs=4, random_state=SEED),
    "LightGBM": lambda: LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=15, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=4, random_state=SEED),
    "CatBoost": lambda: CatBoostClassifier(
        iterations=600, learning_rate=0.05, depth=6, verbose=0, thread_count=4,
        random_seed=SEED),
}


def make_encoder(X: pd.DataFrame, categorical: list[str], scale: bool) -> ColumnTransformer:
    numeric = [c for c in X.columns if c not in categorical]
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])


def encoded_to_original(enc: ColumnTransformer, categorical: list[str], X: pd.DataFrame) -> list[str]:
    """For every encoded column, the name of the original feature it came from."""
    numeric = [c for c in X.columns if c not in categorical]
    ohe = enc.named_transformers_["cat"]
    owners = list(numeric)
    for col, cats in zip(categorical, ohe.categories_):
        owners += [col] * len(cats)
    return owners


def top_decile_lift(y_true: np.ndarray, p: np.ndarray) -> float:
    k = int(np.ceil(0.1 * len(p)))
    top = np.argsort(-p)[:k]
    return y_true[top].mean() / y_true.mean()


def aggregate(shap_values: np.ndarray, owners: list[str], features: list[str]) -> pd.Series:
    """mean |SHAP| per original feature, normalised to sum to 1."""
    per_col = pd.Series(np.abs(shap_values).mean(axis=0), index=owners)
    per_feat = per_col.groupby(level=0).sum().reindex(features).fillna(0.0)
    return per_feat / per_feat.sum()


def run_fold(name, X_tr, y_tr, X_te, y_te, categorical, rng):
    features = list(X_tr.columns)
    idx = rng.choice(len(X_te), size=min(SHAP_ROWS, len(X_te)), replace=False)
    t0 = time.perf_counter()
    if name == "CatBoost":
        cat_idx = [features.index(c) for c in categorical]
        model = MODELS[name]().fit(X_tr, y_tr, cat_features=cat_idx)
        fit_s = time.perf_counter() - t0
        p = model.predict_proba(X_te)[:, 1]
        sv = model.get_feature_importance(
            Pool(X_te.iloc[idx], cat_features=cat_idx), type="ShapValues")[:, :-1]
        imp = aggregate(sv, features, features)
    else:
        enc = make_encoder(X_tr, categorical, scale=(name == "LR"))
        Z_tr = enc.fit_transform(X_tr)
        Z_te = enc.transform(X_te)
        model = MODELS[name]().fit(Z_tr, y_tr)
        fit_s = time.perf_counter() - t0
        p = model.predict_proba(Z_te)[:, 1]
        if name == "LR":
            background = Z_tr[rng.choice(len(Z_tr), size=min(500, len(Z_tr)), replace=False)]
            sv = shap.LinearExplainer(model, background).shap_values(Z_te[idx])
        else:
            sv = shap.TreeExplainer(model).shap_values(Z_te[idx])
            if isinstance(sv, list):
                sv = sv[1]
            if sv.ndim == 3:
                sv = sv[:, :, 1]
        imp = aggregate(sv, encoded_to_original(enc, categorical, X_tr), features)
    y = y_te.to_numpy()
    metrics = {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "lift_top10": top_decile_lift(y, p),
        "fit_seconds": fit_s,
    }
    return metrics, imp


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    metric_rows, shap_rows = [], []
    for ds_name, loader in DATASETS.items():
        X, y, categorical = loader()
        cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
        for fold, (tr, te) in enumerate(cv.split(X, y)):
            for model_name in MODELS:
                rng = np.random.default_rng(SEED + fold)
                m, imp = run_fold(model_name, X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te],
                                  categorical, rng)
                metric_rows.append({"dataset": ds_name, "model": model_name, "fold": fold, **m})
                shap_rows += [{"dataset": ds_name, "model": model_name, "fold": fold,
                               "feature": f, "importance": v} for f, v in imp.items()]
                print(f"{ds_name:6s} fold {fold:2d} {model_name:8s} "
                      f"AUC={m['roc_auc']:.3f} PR-AUC={m['pr_auc']:.3f}", flush=True)
    pd.DataFrame(metric_rows).to_csv(RESULTS / "metrics_by_fold.csv", index=False)
    pd.DataFrame(shap_rows).to_csv(RESULTS / "shap_importance_by_fold.csv", index=False)
    print(f"Saved results to {RESULTS}")


if __name__ == "__main__":
    main()
