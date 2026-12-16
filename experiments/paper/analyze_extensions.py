"""Summarize the follow-up experiments (after run_extensions.py).

Usage (from the repository root):
    python experiments/paper/analyze_extensions.py
Writes results/ext_summary.csv (Table IV of the paper) and prints the details.
"""

from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
TREES = ["RF", "XGBoost", "LightGBM", "CatBoost"]


def pair_group(r) -> str:
    if r.kind == "seed":
        return "same model, other seed"
    if "LR" in (r.model_a, r.model_b):
        return "LR vs tree model"
    return "tree vs tree model"


def main():
    m = pd.read_csv(RESULTS / "ext_metrics.csv")
    g = pd.read_csv(RESULTS / "ext_global_agreement.csv")
    loc = pd.read_csv(RESULTS / "ext_local_agreement.csv")

    acc = m.groupby(["dataset", "variant", "model"])[["roc_auc", "pr_auc"]].mean().unstack("variant")
    print("Accuracy, full vs de-duplicated features (mean over 5 folds and seeds)")
    print(acc.round(3).to_string(), "\n")

    keys = ["dataset", "variant", "fold", "kind", "model_a", "seed_a", "model_b", "seed_b"]
    both = g.merge(loc, on=keys)
    both["pairs"] = both.apply(pair_group, axis=1)
    summary = (both.groupby(["dataset", "variant", "pairs"])
               [["kendall_tau", "top5_jaccard", "top3_local_jaccard"]].mean().round(3))
    summary.to_csv(RESULTS / "ext_summary.csv")
    print("Agreement by kind of pair")
    print(summary.to_string(), "\n")

    seed = both[both.kind == "seed"].groupby(["dataset", "variant", "model_a"])[
        ["kendall_tau", "top5_jaccard", "top3_local_jaccard"]].mean().round(3)
    print("Seed-to-seed agreement per model")
    print(seed.to_string(), "\n")

    model = both[both.kind == "model"].groupby(["dataset", "variant", "model_a", "model_b"])[
        ["kendall_tau", "top3_local_jaccard"]].mean().round(3)
    print("Model-to-model agreement per pair")
    print(model.to_string())


if __name__ == "__main__":
    main()
