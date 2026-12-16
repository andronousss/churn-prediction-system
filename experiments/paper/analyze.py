"""Turn fold-level results into the tables and statistics used in the paper.

Usage (after run_experiments.py, from the repository root):
    python experiments/paper/analyze.py
Writes to results/: summary_metrics.csv, stats_tests.csv, stability_within.csv,
agreement_between.csv, agreement_between_grouped.csv, top_features.csv.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, kendalltau, spearmanr, t as t_dist, wilcoxon

from datasets import DATASETS

RESULTS = Path(__file__).resolve().parent / "results"
MODELS = ["LR", "RF", "XGBoost", "LightGBM", "CatBoost"]
METRICS = ["roc_auc", "pr_auc", "brier", "lift_top10", "fit_seconds"]
TOP_K = 5
CORR_THRESHOLD = 0.8  # numeric features with |Spearman| >= this are put in one group


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvalues)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def corrected_ttest(diff: np.ndarray, test_train_ratio: float = 1 / 4) -> float:
    """Nadeau-Bengio corrected resampled t-test (two-sided p-value) for repeated k-fold CV.
    The variance is inflated by n_test/n_train because training sets of folds overlap."""
    diff = np.asarray(diff)
    n = len(diff)
    var = diff.var(ddof=1)
    if var == 0:
        return 1.0
    t_stat = diff.mean() / np.sqrt((1 / n + test_train_ratio) * var)
    return float(2 * t_dist.sf(abs(t_stat), df=n - 1))


def jaccard_top(a: pd.Series, b: pd.Series, k: int = TOP_K) -> float:
    ta, tb = set(a.nlargest(k).index), set(b.nlargest(k).index)
    return len(ta & tb) / len(ta | tb)


def correlated_groups(ds_name: str) -> dict[str, str]:
    """Feature -> group name. Numeric features linked by |Spearman| >= threshold
    (connected components) share a group; every other feature is its own group."""
    X, _, categorical = DATASETS[ds_name]()
    numeric = [c for c in X.columns if c not in categorical]
    rho = np.abs(spearmanr(X[numeric]).statistic)
    parent = {c: c for c in X.columns}

    def find(c):
        while parent[c] != c:
            c = parent[c]
        return c

    for i, j in combinations(range(len(numeric)), 2):
        if rho[i, j] >= CORR_THRESHOLD:
            parent[find(numeric[j])] = find(numeric[i])
    members = {}
    for c in X.columns:
        members.setdefault(find(c), []).append(c)
    return {c: "+".join(members[find(c)]) for c in X.columns}


def agreement(s: pd.DataFrame) -> pd.DataFrame:
    """Between-model agreement on the same fold, averaged over folds."""
    rows = []
    for ds, d in s.groupby("dataset"):
        for a, b in combinations(MODELS, 2):
            taus, jacs = [], []
            for fold in sorted(d.fold.unique()):
                ia = d[(d.model == a) & (d.fold == fold)].set_index("feature").importance
                ib = d[(d.model == b) & (d.fold == fold)].set_index("feature").importance.reindex(ia.index)
                taus.append(kendalltau(ia, ib).statistic)
                jacs.append(jaccard_top(ia, ib))
            rows.append({"dataset": ds, "model_a": a, "model_b": b,
                         "kendall_tau_mean": np.mean(taus), "top5_jaccard_mean": np.mean(jacs)})
    return pd.DataFrame(rows)


def within_stability(s: pd.DataFrame) -> pd.DataFrame:
    """Stability of one model's SHAP ranking across the CV folds."""
    rows = []
    for (ds, model), d in s.groupby(["dataset", "model"]):
        wide = d.pivot(index="fold", columns="feature", values="importance")
        taus, jacs = [], []
        for i, j in combinations(wide.index, 2):
            taus.append(kendalltau(wide.loc[i], wide.loc[j]).statistic)
            jacs.append(jaccard_top(wide.loc[i], wide.loc[j]))
        top1 = wide.idxmax(axis=1)
        rows.append({"dataset": ds, "model": model,
                     "kendall_tau_mean": np.mean(taus), "kendall_tau_min": np.min(taus),
                     "top5_jaccard_mean": np.mean(jacs),
                     "top1_feature": top1.mode()[0],
                     "top1_share": (top1 == top1.mode()[0]).mean()})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("dataset")[["kendall_tau_mean", "top5_jaccard_mean"]].agg(["mean", "min", "max"]).round(3)


def main():
    m = pd.read_csv(RESULTS / "metrics_by_fold.csv")
    s = pd.read_csv(RESULTS / "shap_importance_by_fold.csv")

    # 1) Mean and std of every metric.
    summary = m.groupby(["dataset", "model"])[METRICS].agg(["mean", "std"]).round(4)
    summary.to_csv(RESULTS / "summary_metrics.csv")
    print(summary.to_string(), "\n")

    # 2) Friedman test over folds + Wilcoxon of the best model (by mean) vs each other, Holm-adjusted.
    rows = []
    for ds, d in m.groupby("dataset"):
        for metric in ["roc_auc", "pr_auc"]:
            wide = d.pivot(index="fold", columns="model", values=metric)[MODELS]
            stat, p = friedmanchisquare(*[wide[c] for c in MODELS])
            ranks = wide.rank(axis=1, ascending=False).mean()
            best = wide.mean().idxmax()
            others = [c for c in MODELS if c != best]
            raw = [wilcoxon(wide[best], wide[c]).pvalue for c in others]
            cor = [corrected_ttest(wide[best] - wide[c]) for c in others]
            for c, pr, pa, pc, pca in zip(others, raw, holm(raw), cor, holm(cor)):
                rows.append({"dataset": ds, "metric": metric, "friedman_chi2": stat,
                             "friedman_p": p, "best": best, "vs": c,
                             "mean_diff": wide[best].mean() - wide[c].mean(),
                             "wilcoxon_p": pr, "holm_p": pa,
                             "corrected_t_p": pc, "corrected_t_holm_p": pca,
                             "avg_rank_vs": ranks[c], "avg_rank_best": ranks[best]})
    stats = pd.DataFrame(rows)
    stats.to_csv(RESULTS / "stats_tests.csv", index=False)
    print(stats.round(4).to_string(), "\n")

    # 3) Within-model stability across folds.
    within = within_stability(s)
    within.to_csv(RESULTS / "stability_within.csv", index=False)
    print(within.round(3).to_string(), "\n")

    # 4) Between-model agreement.
    between = agreement(s)
    between.to_csv(RESULTS / "agreement_between.csv", index=False)
    print(between.round(3).to_string(), "\n", summarize(between), "\n")

    # 4b) The same after summing importances of strongly correlated features into groups
    # (e.g. day minutes + day charge): how much disagreement is only credit-splitting?
    grouped = []
    for ds, d in s.groupby("dataset"):
        groups = correlated_groups(ds)
        print(ds, "groups:", sorted({g for g in groups.values() if "+" in g}))
        g = d.assign(feature=d.feature.map(groups))
        grouped.append(g.groupby(["dataset", "model", "fold", "feature"]).importance.sum().reset_index())
    grouped = pd.concat(grouped)
    between_g = agreement(grouped)
    between_g.to_csv(RESULTS / "agreement_between_grouped.csv", index=False)
    print(between_g.round(3).to_string(), "\n", summarize(between_g), "\n")
    print(within_stability(grouped).round(3).to_string(), "\n")

    # 5) Mean importance and rank of each feature per model.
    mean_imp = s.groupby(["dataset", "model", "feature"]).importance.mean().reset_index()
    mean_imp["rank"] = mean_imp.groupby(["dataset", "model"]).importance.rank(ascending=False)
    mean_imp.to_csv(RESULTS / "top_features.csv", index=False)
    for ds, d in mean_imp.groupby("dataset"):
        print(ds)
        print(d.pivot(index="feature", columns="model", values="rank")[MODELS]
              .sort_values("CatBoost").head(10).to_string(), "\n")


if __name__ == "__main__":
    main()
