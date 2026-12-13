# Churn Prediction System (ChurnScope)

Diploma project: **Development of a system for analysis and prediction of subscriber churn in online services**.

Astana IT University, Software Engineering, group SE-2429. Individual project.
Supervisor: PhD Aigerim Bakiyeva.

## Goal

Help small subscription businesses (online schools, streaming, SaaS) see which
subscribers are likely to cancel, understand **why**, and act before they leave.
The system loads subscriber data, trains a churn prediction model, and shows
risk scores and the main churn factors in a web dashboard.

Case study: EdTech (online schools). Main dataset: KKBox churn;
additional: Telco Customer Churn, OULAD.

## Planned stack (not final)

| Area | Technology |
|------|------------|
| Language | Python |
| Data processing | pandas |
| ML models | scikit-learn, CatBoost |
| Explanations | SHAP |
| API | FastAPI |
| Database | SQLite → PostgreSQL |
| UI | Streamlit |
| Tests | pytest |
| Deployment | Docker |

## Repository structure

```
docs/       project documents (proposal, requirements, reports)
diagrams/   context, use case and component diagrams (.drawio sources + .png)
notebooks/  Jupyter notebooks with data analysis (EDA) and experiments
src/        application source code (Python package `churn`)
tests/      automated tests
config/     configuration files (no secrets)
```

Datasets (`data/`), trained models and `.env` files are not stored in the
repository (see `.gitignore`).

## Getting started

```bash
git clone https://github.com/andronousss/churn-prediction-system.git
cd churn-prediction-system

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
python src/churn/data.py        # downloads the Telco dataset into data/
python src/churn/model.py       # trains the baseline model, prints metrics
pytest                          # runs the tests
jupyter notebook notebooks/     # opens the analysis notebooks
```

## Workflow

- Tasks are tracked in YouTrack (project `DIP`).
- Every branch and commit starts with the task ID, e.g. `DIP-1-project-setup`,
  `DIP-1 add folder structure`.
- Work happens in branches and is merged into `main` through pull requests.
  `main` contains only verified work.
- Milestones are marked with tags: `pre-defense-1`, `pre-defense-2`, `final-pre-defense`.

## Status

- DIP-1: project setup
- DIP-2: Python environment, Telco dataset loader, first data analysis (`notebooks/01_telco_eda.ipynb`)
- DIP-3: baseline model, logistic regression, ROC-AUC 0.84 (see [docs/experiments.md](docs/experiments.md))
