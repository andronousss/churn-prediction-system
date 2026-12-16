"""Load the public churn datasets for the paper.

Both files are downloaded once into data/ at the repository root
(data/ is gitignored, so datasets never get into git).

- telco:  IBM Telco Customer Churn, 7,043 subscribers, 26.5% churn.
- orange: Orange/BigML telecom churn as distributed by the PMLB benchmark
          ("churn" dataset), 5,000 subscribers, 14.1% churn.
- oulad:  (optional, not in the paper) Open University Learning Analytics Dataset (Kuzilek et al., 2017),
          a non-telecom subscription service: students who are still enrolled
          on day 30 of a module, churn = later withdrawal. 27,466 rows, 18.3% churn.
"""

import zipfile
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

# The Open University page (analyse.kmi.open.ac.uk) no longer serves the file;
# UCI hosts the same zip (dataset id 349, CC BY 4.0).
OULAD_URL = (
    "https://archive.ics.uci.edu/static/public/349/"
    "open+university+learning+analytics+dataset.zip"
)
OULAD_CUTOFF_DAY = 30  # only information known by this day of the module is used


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


def _build_oulad_table(raw: Path, cutoff: int = OULAD_CUTOFF_DAY) -> pd.DataFrame:
    """One row per (module presentation, student) still enrolled on day `cutoff`.

    Churn = final_result "Withdrawn". Students who unregistered on or before the
    cutoff are removed (their outcome is already known). Behaviour features use
    only VLE clicks and assessment submissions dated on or before the cutoff,
    so nothing from after the prediction moment leaks into X.
    """
    key = ["code_module", "code_presentation", "id_student"]
    with zipfile.ZipFile(raw) as z:
        def read(name, **kw):
            with z.open(name) as f:
                return pd.read_csv(f, na_values="?", **kw)

        info = read("studentInfo.csv")
        reg = read("studentRegistration.csv")
        assessments = read("assessments.csv")
        student_assess = read("studentAssessment.csv")
        vle_sites = read("vle.csv", usecols=["id_site", "activity_type"])
        clicks = read("studentVle.csv")

    df = info.merge(reg, on=key)
    df = df[~(df["date_unregistration"] <= cutoff)].copy()

    # Virtual learning environment activity up to the cutoff day.
    clicks = clicks[clicks["date"] <= cutoff].merge(vle_sites, on="id_site", how="left")
    g = clicks.groupby(key)
    act = pd.DataFrame({
        "clicks_total": g["sum_click"].sum(),
        "clicks_before_start": clicks[clicks["date"] < 0].groupby(key)["sum_click"].sum(),
        "active_days": g["date"].nunique(),
        "days_since_last_click": cutoff - g["date"].max(),
    })
    for activity in ["forumng", "quiz", "resource"]:
        sel = clicks[clicks["activity_type"] == activity]
        act[f"clicks_{activity}"] = sel.groupby(key)["sum_click"].sum()
    df = df.merge(act.reset_index(), on=key, how="left")
    no_clicks = df["active_days"].isna()
    count_cols = [c for c in act.columns if c != "days_since_last_click"]
    df[count_cols] = df[count_cols].fillna(0)
    # Never logged in: treat as "inactive since the module opened" (day -cutoff).
    df.loc[no_clicks, "days_since_last_click"] = 2 * cutoff

    # Assessments due by the cutoff and submitted by the cutoff.
    due = assessments[assessments["date"] <= cutoff]
    sub = student_assess.merge(due[["id_assessment", "code_module", "code_presentation"]],
                               on="id_assessment")
    sub = sub[sub["date_submitted"] <= cutoff]
    ga = sub.groupby(key)
    df = df.merge(pd.DataFrame({
        "assessments_submitted": ga["id_assessment"].nunique(),
        "assessment_mean_score": ga["score"].mean(),
    }).reset_index(), on=key, how="left")
    df["assessments_submitted"] = df["assessments_submitted"].fillna(0)
    df["assessment_mean_score"] = df["assessment_mean_score"].fillna(0)
    df["date_registration"] = df["date_registration"].fillna(df["date_registration"].median())
    df["imd_band"] = df["imd_band"].fillna("unknown")
    df["churn"] = (df["final_result"] == "Withdrawn").astype(int)
    return df.drop(columns=["code_presentation", "id_student", "final_result",
                            "date_unregistration"]).reset_index(drop=True)


def load_oulad() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Return X, y and the list of categorical columns.

    Building the table reads a 450 MB click log, so the result is cached as
    data/oulad_churn.csv and later calls only read that file.
    """
    table = DATA_DIR / "oulad_churn.csv"
    if not table.exists():
        raw = _download(OULAD_URL, DATA_DIR / "oulad.zip")
        _build_oulad_table(raw).to_csv(table, index=False)
    df = pd.read_csv(table)
    y = df["churn"].astype(int)
    X = df.drop(columns=["churn"])
    categorical = ["code_module", "gender", "region", "highest_education",
                   "imd_band", "age_band", "disability"]
    X[categorical] = X[categorical].astype(str)
    numeric = [c for c in X.columns if c not in categorical]
    X[numeric] = X[numeric].astype(float)
    return X, y, categorical


# The paper uses only Telco and MLC++. OULAD is kept as an optional loader
# (not part of the published experiment): add "oulad": load_oulad to use it.
DATASETS = {"telco": load_telco, "orange": load_orange}

if __name__ == "__main__":
    for name, loader in DATASETS.items():
        X, y, cat = loader()
        print(f"{name}: {X.shape[0]} rows, {X.shape[1]} features "
              f"({len(cat)} categorical), churn rate {y.mean():.3f}")
