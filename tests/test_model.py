import numpy as np
import pandas as pd

from churn.model import build_pipeline, split_features, train_and_evaluate


def make_fake_customers(n=200, seed=0):
    """Small made-up dataset: month-to-month customers churn more often."""
    rng = np.random.default_rng(seed)
    contract = rng.choice(["Month-to-month", "Two year"], size=n)
    tenure = rng.integers(0, 72, size=n)
    monthly = rng.uniform(20, 110, size=n)
    churn = ((contract == "Month-to-month") & (tenure < 24)).astype(int)
    return pd.DataFrame(
        {
            "customerID": [f"id{i}" for i in range(n)],
            "Contract": contract,
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": monthly * tenure,
            "Churn": churn,
        }
    )


def test_split_features_removes_target_and_id():
    X, y = split_features(make_fake_customers())
    assert "Churn" not in X.columns
    assert "customerID" not in X.columns
    assert len(X) == len(y)


def test_pipeline_returns_probabilities_between_0_and_1():
    X, y = split_features(make_fake_customers())
    pipeline = build_pipeline(X).fit(X, y)
    probability = pipeline.predict_proba(X)[:, 1]
    assert probability.min() >= 0 and probability.max() <= 1


def test_model_beats_dummy_baseline():
    metrics = train_and_evaluate(make_fake_customers())["metrics"]
    assert metrics["logistic_regression"]["roc_auc"] > metrics["dummy_always_stays"]["roc_auc"]
    assert metrics["logistic_regression"]["recall"] > 0
