# Paper experiment: accuracy and explanation agreement of churn models

Code and results for the conference paper
*"Same Accuracy, Different Reasons: Agreement of Feature Attributions Across Machine
Learning Models for Subscriber Churn Prediction"* (IEEE Digital Generation 2027).

This folder is separate from the diploma application code in `src/churn`.

## Research questions

1. **RQ1** How much better are tree ensembles than logistic regression, and is the difference significant?
2. **RQ2** How stable is one model's SHAP ranking of churn drivers across data resamples?
3. **RQ3** Do equally accurate models agree on the churn drivers, and why not?

## Setup

- Datasets: IBM Telco (7,043 rows) and MLC++ telecom churn from PMLB (5,000 rows), downloaded to `data/` automatically.
- Models: LR, Random Forest, XGBoost, LightGBM, CatBoost, fixed hyper-parameters.
- Protocol: repeated stratified 5-fold CV (3 x 5 = 15 folds, seed 42).
- Metrics: ROC-AUC, PR-AUC, Brier, top-10% lift; Friedman + Wilcoxon/Holm tests.
- Explanations: mean |SHAP| per original feature on 400 held-out rows per fold;
  agreement = Kendall tau and top-5 Jaccard, within a model (across folds) and between models (same fold);
  plus a grouped version where features with |Spearman| >= 0.8 are summed.

## How to run (from the repository root)

```bash
pip install -r experiments/paper/requirements.txt
python experiments/paper/datasets.py         # download + print dataset summary
python experiments/paper/run_experiments.py  # ~20 min on 4 CPU cores
python experiments/paper/analyze.py          # tables + statistical tests
python experiments/paper/make_figures.py     # figures/ for the paper
```

## Files

| File | What it contains |
|------|------------------|
| `results/metrics_by_fold.csv` | metrics of every model on every fold |
| `results/shap_importance_by_fold.csv` | normalized SHAP importance per feature, model, fold |
| `results/summary_metrics.csv` | mean and std (Table II of the paper) |
| `results/stats_tests.csv` | Friedman and Wilcoxon/Holm tests |
| `results/stability_within.csv` | within-model stability (Table III) |
| `results/agreement_between*.csv` | between-model agreement, raw and grouped (Fig. 2) |
| `results/top_features.csv` | mean importance and rank of every feature |
| `figures/` | Fig. 1 and Fig. 2 |

## Main results

| Dataset | Best ROC-AUC | LR ROC-AUC | Between-model tau (trees), raw -> grouped |
|---------|-------------:|-----------:|------------------------------------------:|
| IBM Telco | 0.845 (LR) | 0.845 | 0.79 -> 0.79 |
| MLC++ churn | 0.924 (CatBoost) | 0.826 | 0.60 -> 0.84 |
