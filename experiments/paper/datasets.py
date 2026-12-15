"""Load the two public churn datasets used in the paper.

Both files are downloaded once into data/ at the repository root
(data/ is gitignored, so datasets never get into git).

- telco:  IBM Telco Customer Churn, 7,043 subscribers, 26.5% churn.
- orange: Orange/BigML telecom churn as distributed by the PMLB benchmark
          ("churn" dataset), 5,000 subscribers, 14.1% churn.
"""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"

TELCO_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
ORANGE_URL = (
    "https://media.githubusercontent.com/media/EpistasisLab/pmlb/"
    "master/datasets/churn/churn.tsv.gz"
)


def _download(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url}")
        urlretrieve(url, path)
    return path


def load_telco() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Return X, y and the list of categorical columns."""
    df = pd.read_csv(_download(TELCO_URL, DATA_DIR / "telco_churn.csv"))
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["customerID", "Churn"])
    numeric = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    categorical = [c for c in X.columns if c not in numeric]
    X[categorical] = X[categorical].astype(str)
    return X, y, categorical


def load_orange() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Return X, y and the list of categorical columns.

    "phone number" is a customer identifier, so it is dropped.
    State and area code are stored as integers in PMLB but are categories.
    """
    df = pd.read_csv(_download(ORANGE_URL, DATA_DIR / "orange_churn.tsv.gz"), sep="\t")
    y = df["target"].astype(int)
    X = df.drop(columns=["target", "phone number"])
    X.columns = [c.replace(" ", "_") for c in X.columns]
    categorical = ["state", "area_code"]
    X[categorical] = X[categorical].astype(int).astype(str)
    return X, y, categorical


DATASETS = {"telco": load_telco, "orange": load_orange}

if __name__ == "__main__":
    for name, loader in DATASETS.items():
        X, y, cat = loader()
        print(f"{name}: {X.shape[0]} rows, {X.shape[1]} features "
              f"({len(cat)} categorical), churn rate {y.mean():.3f}")
