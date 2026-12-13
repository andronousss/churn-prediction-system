"""Baseline churn model: logistic regression.

Run from the repository root (after `python src/churn/data.py`):

    python src/churn/model.py

It trains the model on 80% of customers, tests it on the other 20%,
prints the metrics and saves the model to models/ (gitignored).
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churn"
ID_COLUMN = "customerID"
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"


def split_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate input columns (X) from the answer we predict (y)."""
    X = df.drop(columns=[TARGET, ID_COLUMN], errors="ignore")
    y = df[TARGET]
    return X, y


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    """Preprocessing + logistic regression in one object.

    - Numbers are scaled to a similar range (StandardScaler).
    - Text categories ("Month-to-month", "Fiber optic", ...) become 0/1 columns
      (OneHotEncoder).
    - class_weight="balanced" makes the model care more about the rarer
      churned customers, so it does not just predict "stays" for everyone.
    """
    numeric = [c for c in NUMERIC_FEATURES if c in X.columns]
    categorical = [c for c in X.columns if c not in numeric]
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    return Pipeline([("preprocess", preprocess), ("model", model)])


def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute the metrics we agreed to use for an imbalanced problem."""
    predicted = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, predicted), 3),
        "precision": round(precision_score(y_test, predicted, zero_division=0), 3),
        "recall": round(recall_score(y_test, predicted), 3),
        "f1": round(f1_score(y_test, predicted), 3),
        "roc_auc": round(roc_auc_score(y_test, probability), 3),
    }


def train_and_evaluate(df: pd.DataFrame, random_state: int = 42) -> dict:
    """Train the dummy baseline and logistic regression, return both results."""
    X, y = split_features(df)
    # stratify=y keeps the same churn share (26.5%) in train and test parts
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    # The simplest possible "model": always predicts the most common class.
    # Any real model must beat it.
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

    pipeline = build_pipeline(X_train).fit(X_train, y_train)

    return {
        "pipeline": pipeline,
        "metrics": {
            "dummy_always_stays": evaluate(dummy, X_test, y_test),
            "logistic_regression": evaluate(pipeline, X_test, y_test),
        },
    }


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(REPO_ROOT / "src"))  # so `import churn` works
    from churn.data import load_telco

    result = train_and_evaluate(load_telco())
    print(json.dumps(result["metrics"], indent=2))

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(result["pipeline"], MODELS_DIR / "baseline_logreg.joblib")
    (MODELS_DIR / "baseline_metrics.json").write_text(
        json.dumps(result["metrics"], indent=2)
    )
    print(f"Model saved to {MODELS_DIR / 'baseline_logreg.joblib'}")
