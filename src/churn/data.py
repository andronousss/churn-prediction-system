"""Download and load the Telco Customer Churn dataset.

Run from the repository root to download the CSV into data/:

    python src/churn/data.py

The data/ folder is listed in .gitignore, so datasets never get into git.
"""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

# Public copy of the IBM Telco Customer Churn dataset (7,043 customers).
TELCO_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
TELCO_PATH = DATA_DIR / "telco_churn.csv"


def download_telco(path: Path = TELCO_PATH) -> Path:
    """Download the dataset if it is not on disk yet. Returns the file path."""
    if path.exists():
        print(f"Already downloaded: {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {TELCO_URL} ...")
    urlretrieve(TELCO_URL, path)
    print(f"Saved to {path}")
    return path


def clean_telco(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the known problems of the raw Telco file.

    - TotalCharges is text and is blank for 11 new customers (tenure = 0):
      convert it to a number and fill the blanks with 0.
    - Churn is "Yes"/"No": convert it to 1/0 so a model can learn from it.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def load_telco(path: Path = TELCO_PATH) -> pd.DataFrame:
    """Read the downloaded CSV and return a cleaned DataFrame."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python src/churn/data.py` first."
        )
    return clean_telco(pd.read_csv(path))


if __name__ == "__main__":
    download_telco()
