# Experiment log

Every model result is recorded here with the date, data, settings and metrics,
so results can be compared and reproduced.

Metrics: the data is imbalanced (26.5% churn), so **accuracy is not the main metric**.
Main metrics: **ROC-AUC** (how well the model ranks risky customers above safe ones)
and **recall** (share of real churners the model catches), with precision and F1.

## EXP-1 Baseline: logistic regression (DIP-3, 2026-12-13)

- **Data:** IBM Telco Customer Churn, 7,043 customers, cleaned by `churn.data.load_telco`.
- **Split:** 80% train / 20% test (1,409 customers), stratified by churn, `random_state=42`.
- **Features:** all 19 columns except `customerID`; 3 numeric scaled, 16 categorical one-hot encoded.
- **Model:** `LogisticRegression(class_weight="balanced", max_iter=1000)`.
- **Run:** `python src/churn/model.py`

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|---------:|----------:|-------:|---:|--------:|
| Dummy (always "stays") | 0.735 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | 0.738 | 0.504 | 0.783 | 0.614 | 0.842 |

**Conclusions**

- Accuracy is almost the same for both models (0.74), which shows why accuracy is
  useless here: the dummy model catches **no** churners.
- Logistic regression catches **78%** of customers who really left (recall 0.78).
  About half of the customers it flags really leave (precision 0.50): for a retention
  campaign this is acceptable, because contacting a loyal customer costs little.
- ROC-AUC 0.84 is the **baseline** that the next models (CatBoost, etc.) must beat.

**Next:** gradient boosting (CatBoost), cross-validation instead of one split,
choosing the decision threshold, explaining predictions (SHAP).

## Paper experiment: 5 models x 2 datasets, SHAP agreement (2026-12-13)

Separate study for the IEEE Digital Generation 2027 paper; full details in
[`experiments/paper/README.md`](../experiments/paper/README.md).

- Repeated stratified 5-fold CV (15 folds) instead of one split.
- IBM Telco: all models 0.838-0.845 ROC-AUC; logistic regression (0.845) is as good as CatBoost (0.843).
- MLC++ churn: tree ensembles 0.917-0.924 vs logistic regression 0.826.
- SHAP rankings of equally accurate models disagree when features are near-duplicates
  (e.g. day minutes and day charge); grouping correlated features fixes most of it.
