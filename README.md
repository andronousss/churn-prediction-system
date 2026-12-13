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
src/        application source code
tests/      automated tests
config/     configuration files (no secrets)
```

Datasets (`data/`), trained models and `.env` files are not stored in the
repository (see `.gitignore`).

## Workflow

- Tasks are tracked in YouTrack (project `DIP`).
- Every branch and commit starts with the task ID, e.g. `DIP-1-project-setup`,
  `DIP-1 add folder structure`.
- Work happens in branches and is merged into `main` through pull requests.
  `main` contains only verified work.
- Milestones are marked with tags: `pre-defense-1`, `pre-defense-2`, `final-pre-defense`.

## Status

Project setup (DIP-1).
