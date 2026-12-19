# ChurnScope: Development of a System for Analysis and Forecasting of Subscriber Churn in Online Services

**Project proposal.** Astana IT University, School of Software Engineering.
Student: Andreyev Alexander Nikolayevich, group SE-2429. Supervisor: PhD Aigerim Bakiyeva.
Project type: individual diploma project. Astana 2026.

The text below follows the project proposal (`Churn_Project_Proposal_Andreyev.docx`).

**RU:** Разработка системы анализа и прогнозирования оттока подписчиков онлайн-сервисов

**EN:** Development of a System for Analysis and Forecasting of Subscriber Churn in Online Services

**KK:** Онлайн-сервистер жазылушыларының кетуін талдау және болжау жүйесін әзірлеу \[verify translation\]

## Summary

The system takes subscriber data of an online subscription service (activity, content usage, payments, support requests), estimates for each subscriber the probability of churn in the next 30 days, explains the main reasons for each estimate, and shows churn dynamics and revenue at risk on a dashboard. It targets small and medium services without an in-house data science team.

## Contributor and supervisor

| **Role**                   | **Name**                                 | **Responsibilities**                                                      |
|----------------------------|------------------------------------------|---------------------------------------------------------------------------|
| Student (sole contributor) | Andreyev Alexander Nikolayevich, SE-2429 | Research, data pipeline, models, backend, dashboard, tests, documentation |
| Supervisor                 | PhD Aigerim Bakiyeva                     | Review of key deliverables and decisions at agreed checkpoints            |

## Links

- YouTrack: https://andronousss.youtrack.cloud/projects/DIP
- GitHub repository: <https://github.com/andronousss/churn-prediction-system>

# 1. Proposal

### Problem statement

Subscription services earn revenue only while customers keep paying, so every cancelled subscription is lost recurring revenue. Small and medium services usually learn that a customer has left only after the cancellation. Their dashboards (or billing reports) show how many customers churned last month, but not which current customers are likely to leave next and why. Building an in-house churn model requires a data scientist, which small teams usually cannot afford, and tools that do predict churn are sold mainly in enterprise plans (see Section 4).

**Verified facts:**

- Machine learning models predict churn well on public subscription datasets; for example, XGBoost reached AUC-ROC 0.932 on the IBM Telco dataset, and SHAP produced per-customer explanations (El Attar and El-Hajj, 2026).
- Among the checked revenue analytics tools (ChartMogul, Baremetrics), none offers per-customer churn prediction; Amplitude offers per-user predictions only in its Enterprise plan; ChurnZero starts at \$12,000 per year (Section 4, checked 12 Dec 2026).

**Assumptions (to be tested by interviews and data):**

- Small subscription services in Kazakhstan (online schools, fitness and media apps, small SaaS) do not track churn risk per customer and would act on a ranked list with reasons.
- Acquiring a new customer costs more than retaining one. The common "5 to 25 times" figure (Gallo, HBR, 2014) has no published empirical study behind it and is used only as an industry estimate.
- Existing tools do not support local payment providers and Russian/Kazakh interfaces \[verify on vendor integration pages\].

### Target users

| **Persona**                                     | **Main question**                          | **What the system gives**                                   |
|-------------------------------------------------|--------------------------------------------|-------------------------------------------------------------|
| Founder / owner of a small subscription service | How much revenue are we losing, and where? | Monthly churn trend, revenue at risk, worst plans           |
| Product manager / analyst                       | Why do people leave?                       | Top churn drivers (SHAP) by plan and segment                |
| Retention marketer / customer support           | Whom should I contact this week?           | Ranked list of at-risk subscribers with reasons, CSV export |
| System administrator                            | How do I deploy and update it?             | Docker deployment, data upload, model retraining            |

Case study: EdTech, where churn means students dropping out of online courses (public dataset OULAD). Online schools are also the main group for user interviews.

### Goal

Develop and evaluate a web system that predicts which subscribers of an online service are likely to churn in the next 30 days, explains each prediction, and shows on public datasets that the selected model outperforms simple baselines.

### Objectives

- Select and prepare public churn datasets (KKBox subscription data as the main dataset; IBM Telco and OULAD as additional ones) and define the churn label and prediction window.
- Perform exploratory data analysis and fix numeric quality thresholds \[T\] before experiments.
- Build behavioural, payment and tenure features without data leakage (only data available before the prediction date).
- Train and compare models (Logistic Regression as baseline, Random Forest, CatBoost, optionally LightGBM/XGBoost) with time-based validation, handling class imbalance.
- Explain predictions globally and per subscriber with SHAP and turn them into plain-language reasons.
- Implement a backend (FastAPI) and a dashboard (Streamlit) with an at-risk list, subscriber card, churn trends and data upload.
- Verify the system with tests and metrics, and document limitations.

### Expected results

A reproducible data and training pipeline; a model comparison against baselines with ROC-AUC, PR-AUC, F1 and recall/precision at top-k; per-subscriber explanations; a working web dashboard deployed with Docker; a repository with documentation and tests; the thesis report and a conference paper (IEEE student conference, Feb 2027).

### Scope

**In scope:** B2C subscription services, prediction of churn within 30 days at subscriber level, tabular data from CSV upload, public datasets, explanations of predictions, a dashboard for one organisation.

**Out of scope:** automatic retention campaigns (emails, discounts), measuring the causal effect of retention actions, real-time streaming data, direct integration with billing systems (future work), multi-tenant SaaS hosting, mobile app.

### Engineering complexity

Large event-level data processing (KKBox: millions of transaction and user-log rows), time-aware feature construction without leakage, class imbalance, honest model comparison with time-based splits, probability calibration, per-subscriber explainability, separation of offline ML computation from the online API, and an interactive dashboard.

### Related work and differentiation

Churn prediction is a well-studied problem, mostly in telecom, with gradient boosting and SHAP as common methods (Section 3). This project differs by (a) focusing on small subscription services without data teams, (b) comparing models against simple baselines under time-based validation instead of random splits, (c) turning SHAP values into plain-language reasons for each subscriber, and (d) delivering results as a self-hosted open-source web service. It makes no claim of being the first churn prediction system.

# 2. Evidence of relevance

**Status: planned.** Interviews have not been conducted yet. Target: 5 interviews minimum (requirement: 3–5), with 2–3 more if possible, mainly with online schools and other small subscription services in Kazakhstan.

### Hypotheses to test

| **ID** | **Hypothesis**                                                | **Confirmed if**                                          |
|--------|---------------------------------------------------------------|-----------------------------------------------------------|
| H1     | Services notice churn only after cancellation                 | At least 3 of 5 respondents have no early-warning process |
| H2     | Teams do not know the main reasons for churn                  | Respondents cannot name reasons backed by data            |
| H3     | A ranked list of at-risk customers with reasons would be used | At least 3 of 5 say they would act on it weekly           |
| H4     | Paid churn tools are too expensive or complex for them        | Respondents do not use such tools, citing price or setup  |
| H5     | Data can be exported as CSV (activity, payments)              | Respondents confirm they can export such data             |

### Interview questions (20–30 minutes)

1. What does your service sell by subscription, and roughly how many active subscribers do you have?
2. How do you find out that a customer has stopped paying or stopped using the service?
3. What do you do when you notice it? Describe the last case.
4. Which data do you collect about customers (logins, lessons watched, payments, support tickets)? Can you export it?
5. Which tools do you use for analytics now? What is missing in them?
6. If you received every week a list of customers likely to leave, with reasons, what would you do with it?
7. Who in your team would use such a list?
8. Would you install a free tool on your own server, or prefer a cloud service? Why?

### Respondents

| **\#** | **Role**    | **Company type** | **Date**    | **Format**  | **Key findings** | **Hypotheses affected** |
|--------|-------------|------------------|-------------|-------------|------------------|-------------------------|
| 1      | \[TO FILL\] | \[TO FILL\]      | \[TO FILL\] | \[TO FILL\] | \[TO FILL\]      | \[TO FILL\]             |
| 2      | \[TO FILL\] | \[TO FILL\]      | \[TO FILL\] | \[TO FILL\] | \[TO FILL\]      | \[TO FILL\]             |
| 3      | \[TO FILL\] | \[TO FILL\]      | \[TO FILL\] | \[TO FILL\] | \[TO FILL\]      | \[TO FILL\]             |
| 4      | \[TO FILL\] | \[TO FILL\]      | \[TO FILL\] | \[TO FILL\] | \[TO FILL\]      | \[TO FILL\]             |
| 5      | \[TO FILL\] | \[TO FILL\]      | \[TO FILL\] | \[TO FILL\] | \[TO FILL\]      | \[TO FILL\]             |

### Summary of findings

**\[TO FILL after interviews\]:** which hypotheses were confirmed or rejected, and which requirements in Section 6 changed as a result.

# 3. Literature review

**Status: first version.** 13 sources (12 scientific, 1 industry), checked on publisher pages on 12 Dec 2026. Each source still has to be read in full by the author; until then the "Key result" column is taken from abstracts and results sections.

Requirements: at least 12 sources, at least 8 scientific; most from the last 5 years, plus foundational works.

### Search protocol

- Date of search: 12 December 2026.
- Databases and sites: Google Scholar, arXiv, PubMed Central, MDPI, Frontiers, Springer, DOAJ, NeurIPS proceedings.
- Queries: "customer churn prediction machine learning survey"; "churn prediction SHAP explainable"; "KKBox churn prediction WSDM Cup"; "churn class imbalance SMOTE CatBoost"; "customer churn survival analysis deep learning"; "OULAD student dropout prediction explainable".
- Inclusion: a described dataset, method and evaluation; churn or dropout in subscription-like settings; or a foundational method used in this project (SHAP, CatBoost).
- Exclusion: vendor blogs and marketing pages; works without an evaluation description.

### Themes

1. Churn prediction methods and benchmarks
2. Class imbalance and model tuning
3. Explainability (SHAP) in churn prediction
4. Temporal data and time-to-churn
5. EdTech case: student dropout on OULAD
6. Foundational methods

### Analysis table

| **\#** | **Source**                                                                                                                                                                | **Type**                              | **Data**                                     | **Methods**                                                                              | **Key result**                                                                                    | **Use in this project**                                                              |
|--------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------|----------------------------------------------|------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------|
| 1      | [Geiler, Affeldt, Nadif (2022)](https://ideas.repec.org/p/hal/journl/hal-03824873.html), *Int. J. Data Science and Analytics*, DOI 10.1007/s41060-022-00312-5             | Journal, survey + benchmark           | 16 public churn-like datasets                | 11 supervised and semi-supervised methods × 7 sampling approaches, AUC, Nemenyi test     | No single classifier or sampling method wins on all datasets; an ensemble pipeline is recommended | Justifies comparing several models instead of choosing one in advance                |
| 2      | [Imani, Arabnia (2023)](https://doaj.org/article/9871a6bf8f1e4839a6c2a83d3747da15), *Technologies* 11(6), 167, DOI 10.3390/technologies11060167                           | Journal                               | Public telecom dataset                       | ANN, DT, SVM, RF, LR, XGBoost, LightGBM, CatBoost; SMOTE, SMOTE-Tomek, SMOTE-ENN; Optuna | CatBoost + Optuna: F1 about 93%; ROC-AUC about 91%                                                | Supports CatBoost as a candidate and testing imbalance handling                      |
| 3      | [Sikri, Jameel, Idrees, Kaur (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11161656/), *Scientific Reports* 14, 13097, DOI 10.1038/s41598-024-63750-0                  | Journal                               | Kaggle telecom churn (19 features)           | 8 classifiers; ratio-based balancing vs over/under-sampling                              | XGBoost best: accuracy 89.6%, recall 62.8%                                                        | Shows that high accuracy can hide low recall on churners: report recall and PR-AUC   |
| 4      | [El Attar, El-Hajj (2026)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12929532/), *Frontiers in AI* 9                                                                       | Journal                               | IBM Telco (7,043 customers)                  | 7 models + soft-voting ensemble; SHAP (Tree and Kernel explainers)                       | XGBoost AUC-ROC 0.932; contract type, tenure, tech support are top drivers                        | Closest to the project: model comparison + per-customer SHAP                         |
| 5      | [Maan, Maan (2023)](https://arxiv.org/pdf/2303.00960), *IJCST* 11(1)                                                                                                      | Journal (low-impact)                  | Public telecom sample                        | LR, DT, RF, XGBoost; SHAP force plots                                                    | XGBoost accuracy 0.962 but precision 0.54                                                         | Example of SHAP force plots for single customers; weak evaluation, used with caution |
| 6      | [Gregory (2018)](https://arxiv.org/pdf/1802.03396), WSDM Cup 2018                                                                                                         | Competition paper                     | KKBox: logs, transactions, members (3 years) | XGBoost + LightGBM ensemble; relative time features                                      | 1st of 575 teams, log loss 0.0797                                                                 | Main dataset; feature design for temporal subscription data                          |
| 7      | [Equihua, Nordmark, Ali, Lausen (2023)](https://pdf.arxiv.org/pdf/2304.00575), arXiv                                                                                      | Preprint (not peer-reviewed)          | UK retailer, 17.8M transactions              | LSTM survival model vs Cox PH and Kaplan-Meier                                           | Cox PH has better C-index and Brier score in the reported table                                   | Survival analysis as a possible extension; simple baselines can win                  |
| 8      | [Kuzilek, Hlosta, Zdrahal (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5704676), *Scientific Data* 4, 170171, DOI 10.1038/sdata.2017.171                              | Journal, dataset paper (foundational) | 32,593 students, 7 modules, 7 tables         | Dataset description                                                                      | Open, anonymised learning-analytics data with daily VLE clicks                                    | EdTech case-study dataset                                                            |
| 9      | [Gunasekara, Saarela (2025)](https://www.mdpi.com/2076-3417/15/3/1239), *Applied Sciences* 15(3), 1239, DOI 10.3390/app15031239                                           | Journal                               | OULAD (3 modules, 17,091 samples)            | Decision tree, ANN; SHAP vs LIME                                                         | ANN accuracy 92.1%; SHAP more stable than LIME (98.4% vs 80%)                                     | Supports SHAP over LIME for explanations                                             |
| 10     | [Borna, Saadat, Hojjati, Akbari (2024)](https://www.frontiersin.org/articles/10.3389/feduc.2024.1421479/full), *Frontiers in Education* 9, DOI 10.3389/feduc.2024.1421479 | Journal                               | OULAD click data                             | RF, XGBoost, NN, RNN, LR, ensembles                                                      | RF best at 78.7% accuracy                                                                         | Baseline expectations for the EdTech case                                            |
| 11     | [Lundberg, Lee (2017)](https://arxiv.org/abs/1705.07874), NeurIPS                                                                                                         | Conference (foundational)             | —                                            | SHAP: Shapley-value explanations                                                         | Unified framework for per-prediction feature attributions                                         | Explanation method                                                                   |
| 12     | [Prokhorenkova et al. (2018)](https://arxiv.org/pdf/1706.09516), NeurIPS                                                                                                  | Conference (foundational)             | —                                            | CatBoost: ordered boosting, categorical features                                         | Reduces target leakage in categorical encoding                                                    | Main candidate model                                                                 |
| 13     | [Gallo (2014)](https://hbr.org/2014/10/the-value-of-keeping-the-right-customers), *Harvard Business Review*                                                               | Industry article                      | —                                            | —                                                                                        | States acquisition costs 5–25x more than retention, without a study                               | Motivation only; marked as assumption                                                |

### Critical synthesis

**What is known.** Gradient boosting (XGBoost, LightGBM, CatBoost) is the most frequent best performer on tabular churn data \[2, 3, 4, 6\]. However, a 16-dataset benchmark shows that no method wins everywhere \[1\], so the model must be selected on the project's own data. SHAP is the common way to explain churn models per customer \[4, 5\] and was more stable than LIME in an education setting \[9\].

**Limitations of existing studies.** Most studies use one small telecom dataset (often IBM Telco with about 7,000 rows) and random train/test splits \[3, 4, 5\]. Random splits can overstate quality because a real system predicts the future from the past. Several papers report accuracy on imbalanced data, which hides weak recall on churners \[3, 5\]. Explanations are shown as SHAP plots for analysts, not as plain-language reasons for non-technical users \[4, 5\]. Survival models can be competitive, and simple baselines sometimes win \[7\].

**Decisions for this project.**

- Use a large subscription dataset with event logs (KKBox \[6\]) and time-based splits, not only Telco.
- Compare Logistic Regression baseline, Random Forest and CatBoost on the same split \[1, 2\]; report ROC-AUC, PR-AUC, recall and precision at top-k, not accuracy alone \[3\].
- Handle imbalance with class weights first, SMOTE variants as an experiment \[2\].
- Use SHAP TreeExplainer and convert the top contributions into plain-language reasons \[4, 11\].
- Use OULAD as a second case to test whether the pipeline transfers to EdTech \[8, 9, 10\].

### Still to do

- Read the full text of each source and mark "Read: full text" in a source log.
- Add 2–3 more peer-reviewed sources from 2022–2026 on time-based validation and on churn in streaming or EdTech subscriptions.
- Convert citations to IEEE format for the paper.

# 4. Existing system comparison

### Systems and sources

| **System**                                           | **Type**                            | **Sources checked**                                                                                                                                                          |
|------------------------------------------------------|-------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ChartMogul                                           | Subscription revenue analytics      | [chartmogul.com/features](https://chartmogul.com/features)                                                                                                                   |
| Baremetrics                                          | Subscription revenue analytics      | [baremetrics.com/pricing](https://baremetrics.com/pricing)                                                                                                                   |
| ProfitWell Metrics (Paddle)                          | Free subscription revenue analytics | [paddle.com/profitwell-metrics](https://www.paddle.com/profitwell-metrics)                                                                                                   |
| Amplitude                                            | Product analytics with predictions  | [Amplitude Predictions docs](https://amplitude.com/docs/cdp/audiences/predictions)                                                                                           |
| ChurnZero (Gainsight as a similar enterprise option) | B2B customer success platform       | [Capterra pricing](https://www.capterra.com/p/157980/ChurnZero/pricing/); [ZoomInfo comparison](https://pipeline.zoominfo.com/sales/gainsight-vs-churnzero) (vendor-written) |

### Criteria (8)

1. Per-customer churn prediction
2. Explanation of each prediction
3. Historical churn and revenue reports
4. Usable without an analyst
5. Entry price
6. Self-hosting (data stays with the service)
7. Local payment providers and RU/KZ interface
8. Setup effort

### Comparison matrix

| **Criterion**             | **ChartMogul**                     | **Baremetrics**                        | **ProfitWell Metrics**                                         | **Amplitude**                       | **ChurnZero**                           | **Proposed system**                 |
|---------------------------|------------------------------------|----------------------------------------|----------------------------------------------------------------|-------------------------------------|-----------------------------------------|-------------------------------------|
| 1 Per-customer prediction | No; what-if revenue forecasts only | No                                     | Partly: health scores and at-risk alerts, method not disclosed | Yes: 7–90 day probability per user  | Partly: ChurnScore, weighted rule-based | Yes: 30-day probability             |
| 2 Explanation             | AI answers aggregate questions     | Cancellation surveys (add-on \$129/mo) | Not stated                                                     | Not stated                          | Score components                        | SHAP top reasons in plain language  |
| 3 Historical reports      | Yes, 40+ reports                   | Yes, 28+ metrics                       | Yes                                                            | Product events                      | Partly                                  | Basic churn dashboard               |
| 4 Without an analyst      | Yes                                | Yes                                    | Yes                                                            | No, needs event setup               | Needs a CS team                         | Yes                                 |
| 5 Entry price             | Free start, limits not stated      | \$49/mo                                | Free                                                           | Predictions only in Enterprise plan | From \$12,000/yr                        | Free, open source                   |
| 6 Self-hosting            | No (cloud)                         | No (cloud)                             | No (cloud)                                                     | No (cloud)                          | No (cloud)                              | Yes (Docker)                        |
| 7 Local payments, RU/KZ   | Not verified                       | Not verified                           | Not verified                                                   | Not verified                        | Not verified                            | CSV import; RU/KZ interface planned |
| 8 Setup effort            | Billing integration                | Billing integration                    | Billing integration                                            | SDK event tracking                  | Implementation project                  | CSV upload                          |

Verification date for all cells: 12 December 2026. "Not stated" and "Not verified" cells are open items. Gainsight was not included as a separate column: it targets large B2B teams (typically 3–6 months to implement, third-party estimate of \$100k+ per year), similar to ChurnZero.

### Conclusion

Within the sources checked, the systems fall into three groups: revenue analytics that describe past churn (ChartMogul, Baremetrics, ProfitWell), product analytics where prediction is an enterprise feature (Amplitude), and B2B customer success platforms with health scores (ChurnZero, Gainsight). None of the sources found describes a tool for small B2C subscription services that combines (a) per-subscriber churn prediction, (b) a plain-language explanation of each prediction, and (c) free self-hosted deployment. This is the gap the project targets. The claim is limited to the sources checked and is not an exhaustive survey.

# 5. Technology comparison

**Status: proposed, not yet approved by the supervisor.** Each decision is linked to the requirements in Section 6.

| **Decision**              | **Alternatives**                                                       | **Selected**                                                                                              | **Reason (requirements)**                                                                                                                             |
|---------------------------|------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1\. Churn model           | Logistic Regression; Random Forest; CatBoost; (LightGBM / XGBoost)     | All three compared; CatBoost expected as main model                                                       | Comparison is the research part (FR-05); CatBoost handles categorical features natively and was strong in \[2, 12\]; LR is the interpretable baseline |
| 2\. Explanation method    | SHAP; LIME; permutation importance                                     | SHAP (TreeExplainer)                                                                                      | Per-subscriber explanations (FR-06); exact and fast for tree models; more stable than LIME in \[9\]                                                   |
| 3\. Backend framework     | FastAPI; Flask; Django                                                 | FastAPI                                                                                                   | REST API with automatic OpenAPI docs and request validation (FR-09, NFR-07); lighter than Django for an API-only service                              |
| 4\. User interface        | Streamlit; Plotly Dash; React + charts                                 | Streamlit                                                                                                 | Python-only, fast to build tables and charts for a single developer (FR-07, FR-08); React gives more control but doubles the stack                    |
| 5\. Data storage          | SQLite; PostgreSQL; Parquet files only                                 | Parquet for raw and feature data; SQLite in development, PostgreSQL in Docker for predictions and uploads | Large event logs are read fast from Parquet; the API needs a relational store for results (FR-01, NFR-04)                                             |
| 6\. Component interaction | REST (HTTP/JSON); dashboard reads the database directly; message queue | REST between Streamlit and FastAPI; batch scoring offline                                                 | Keeps UI and backend separate; heavy ML and SHAP are precomputed, not run in the HTTP request (supervisor's advice on AgroWatch; NFR-04)              |
| 7\. Deployment            | Docker Compose; manual install on a VM; PaaS (Render, Railway)         | Docker Compose                                                                                            | Self-hosting is part of the value proposition (NFR-05); one command start (NFR-01)                                                                    |

**Other tools:** Python 3.11+, pandas, scikit-learn, imbalanced-learn (SMOTE experiments), pytest, GitHub Actions for tests, MLflow or a simple CSV log for experiment tracking \[to decide\].

# 6. Requirements specification

Priorities: **M** = must, **S** = should, **C** = could.

Numeric quality thresholds (marked \[T\]) are fixed in this file by a commit **after EDA and before experiments begin**, so criteria are not tuned to results.

## Functional requirements

**FR-01 (M). Load public datasets.**

Load KKBox, IBM Telco and OULAD into one common schema (subscriber, activity, payments, label).

*Accepted when:* one script builds the tables reproducibly, row counts match the source, and the log records date and source.

**FR-02 (M). Upload subscriber data.**

The user uploads a CSV with subscriber data through the interface.

*Accepted when:* a file in the documented template is accepted; a file with missing required columns or wrong types is rejected with a clear message; tests on valid and invalid files pass.

**FR-03 (M). Build features and churn label.**

Compute activity, payment and tenure features for a chosen prediction date and a 30-day churn label.

*Accepted when:* features use only data before the prediction date, and a leakage test passes.

**FR-04 (M). Predict churn.**

Compute for each subscriber the probability of churn in the next 30 days and a risk level (low / medium / high).

*Accepted when:* every subscriber in the scored set has a probability in \[0, 1\] and a level; level thresholds are documented.

**FR-05 (M). Compare models.**

Train and compare Logistic Regression, Random Forest and CatBoost against baselines B0–B1 (Section 9).

*Accepted when:* ROC-AUC, PR-AUC, recall and precision at top-10% are reported for each model on the same time-based test set, and the selected model beats B1 on PR-AUC \[T\].

**FR-06 (M). Explain predictions.**

Show the top 3 reasons for each subscriber's score in plain language, and global feature importance.

*Accepted when:* an explanation is available for every scored subscriber, and each reason maps to a SHAP value of the model.

**FR-07 (M). At-risk list and subscriber card.**

Show a table of subscribers sorted by risk, with filters (plan, risk level) and a card with history and reasons.

*Accepted when:* a user opens the card of the riskiest subscriber in at most 3 actions.

**FR-08 (S). Churn dashboard.**

Show monthly churn rate, churn by plan or segment, and revenue at risk.

*Accepted when:* the charts match values computed independently in a notebook.

**FR-09 (S). REST API.**

Provide endpoints for upload, scoring status, list of at-risk subscribers and one subscriber's explanation.

*Accepted when:* endpoints are described in OpenAPI and covered by API tests.

**FR-10 (C). Export.**

Download the at-risk list as CSV.

*Accepted when:* the file contains subscriber ID, probability, level and top reasons.

**FR-11 (C). Retraining.**

Retrain the model on new data with one command.

*Accepted when:* a new model version is saved with its metrics and the previous one is kept.

**FR-12 (C). Interface language.**

Russian and Kazakh interface in addition to English.

*Accepted when:* all labels switch language without restart.

## Non-functional requirements

**NFR-01 (M). Reproducibility.**

Results rebuild from raw data with one command.

*Accepted when:* make data && make train in a clean environment yields the same metrics (fixed seed).

**NFR-02 (M). Honest validation.**

Train on earlier periods, test on later ones; no random split for final results.

*Accepted when:* splits are described in the verification plan and a test checks that test dates are after training dates.

**NFR-03 (M). Privacy.**

Only public anonymised data in the repository; uploaded data stays on the server.

*Accepted when:* repository review shows .gitignore in place, no data files or secrets committed, and no external calls with subscriber data.

**NFR-04 (S). Performance.**

Scoring and SHAP run offline in batch; pages load precomputed results.

*Accepted when:* the at-risk list page loads in at most \[T\] seconds for 100,000 subscribers on a test machine.

**NFR-05 (M). Self-hosted deployment.**

The whole system starts with Docker Compose.

*Accepted when:* docker compose up on a clean machine starts the API and the dashboard following the README.

**NFR-06 (S). Test coverage.**

Core modules (data, features, model, API) have automated tests.

*Accepted when:* pytest passes in CI and coverage of core modules is at least \[T\]%.

**NFR-07 (M). Documentation.**

README, run instructions and API documentation are provided.

*Accepted when:* a new person runs the project from the instructions.

**NFR-08 (S). Understandable explanations.**

Non-technical users understand the reasons shown.

*Accepted when:* at least 3 of 5 test users correctly describe why a sample subscriber is at risk.

# 7. Architecture and diagrams

### Architecture description

The system has an offline part and an online part. The offline pipeline loads data, builds features, trains models, scores subscribers and computes SHAP explanations in batch, then saves results to the database. The online part only reads precomputed results: the FastAPI backend serves them through a REST API, and the Streamlit dashboard calls the API. Heavy ML work never runs inside an HTTP request.

| **Component**               | **Responsibility**                                                          | **Requirements**    |
|-----------------------------|-----------------------------------------------------------------------------|---------------------|
| Data loader                 | Reads public datasets and uploaded CSV, validates schema, writes Parquet    | FR-01, FR-02        |
| Feature builder             | Builds features and 30-day labels for a prediction date                     | FR-03               |
| Training and evaluation     | Trains LR, RF, CatBoost; logs metrics; saves the selected model             | FR-05, FR-11        |
| Scoring and explanation job | Computes probabilities, risk levels, SHAP values and plain-language reasons | FR-04, FR-06        |
| Database                    | Stores subscribers, scores, explanations, model versions                    | FR-04, FR-06        |
| FastAPI backend             | REST endpoints for upload, list, card, metrics                              | FR-09               |
| Streamlit dashboard         | At-risk list, subscriber card, churn charts, export                         | FR-07, FR-08, FR-10 |

**Actors:** founder / owner, product analyst, retention marketer, system administrator. **External systems:** public datasets (KKBox, Telco, OULAD); in the future, the service's billing or CRM export.

### 1. System Context Diagram

![System context diagram](diagrams/context.png)

*Figure 7.1. System context: ChurnScope, its four user roles and external data sources. Dashed line: planned integration. Editable source: diagrams/context.drawio (draw.io).*

### 2. Use Case Diagram

![Use case diagram](diagrams/use-case.png)

*Figure 7.2. Use cases. «include» marks steps that always run as part of a use case; «extend» marks optional steps. Editable source: diagrams/use-case.drawio (draw.io).*

### 3. Component Diagram (draft)

![Component diagram](diagrams/component.png)

*Figure 7.3. Components. The offline pipeline writes results to the database; FastAPI and Streamlit only read them. Editable source: diagrams/component.drawio (draw.io).*

# 8. UX / prototype

Key screens to design in Figma (or as a Streamlit mock-up):

| **Screen**      | **User**                | **What it shows**                                                                | **Requirement** |
|-----------------|-------------------------|----------------------------------------------------------------------------------|-----------------|
| Data upload     | Administrator / analyst | CSV template, validation errors, upload status                                   | FR-02           |
| At-risk list    | Marketer                | Table sorted by churn probability, filters by plan and risk level, export button | FR-07, FR-10    |
| Subscriber card | Marketer / analyst      | Probability, risk level, top 3 reasons, activity and payment history             | FR-06, FR-07    |
| Churn dashboard | Founder                 | Monthly churn rate, churn by plan, revenue at risk                               | FR-08           |
| Model page      | Analyst                 | Model comparison table and global feature importance                             | FR-05           |

Interactive HTML prototype of the key screens (all numbers are demo data). Source files: prototype/html and prototype/png in the repository; the same screens can be imported into Figma. **\[TO FILL: Figma link, optional\]**

![Overview dashboard](prototype/png/1-overview.png)

*Figure 8.1. Overview dashboard: monthly churn, forecast, revenue at risk, churn by plan and product area (FR-08).*

![At-risk subscriber list](prototype/png/2-at-risk-list.png)

*Figure 8.2. At-risk subscriber list with filters and CSV export (FR-07, FR-10).*

![Subscriber card](prototype/png/3-subscriber-card.png)

*Figure 8.3. Subscriber card: churn probability, top 3 reasons, activity and payment history (FR-06, FR-07).*

![Data upload](prototype/png/4-data-upload.png)

*Figure 8.4. Data upload: CSV template, column check and validation errors (FR-02).*

![Model quality](prototype/png/5-model-quality.png)

*Figure 8.5. Model quality: comparison with baselines, feature importance, calibration (FR-05).*

**\[TO FILL: example API request and response, e.g. GET /subscribers/{id}/explanation\]**

# 9. Verification and evaluation plan

The project aim is achieved if the selected model beats the baselines on a time-based test set, explanations are available for every subscriber, and all M requirements pass their acceptance checks.

### Data split

- **KKBox (main):** train on earlier months, validate on the next month, test on the last month (following the WSDM Cup setup \[6\]).
- **Telco:** no time column, so stratified 5-fold cross-validation; results reported separately and not used for the main claim.
- **OULAD (EdTech case):** train on earlier course presentations, test on later ones; prediction made at fixed course weeks \[T\].

### Baselines

| **ID** | **Baseline**                                             | **Why**                            |
|--------|----------------------------------------------------------|------------------------------------|
| B0     | Majority class / random ranking                          | Lower bound                        |
| B1     | Simple rule: no activity for N days, or a failed payment | What a small team could do by hand |
| B2     | Logistic Regression                                      | Simple, interpretable ML model     |

### Metrics

| **Metric**                      | **What it shows**                                    | **Target**                    |
|---------------------------------|------------------------------------------------------|-------------------------------|
| ROC-AUC                         | Overall ranking quality                              | Selected model \> B2 \[T\]    |
| PR-AUC                          | Quality on the rare churn class                      | Selected model \> B1 by \[T\] |
| Recall and precision at top 10% | How many churners a weekly contact list catches      | Reported for all models       |
| Brier score / calibration curve | Whether 70% means 70%                                | Reported; calibrate if needed |
| SHAP stability                  | Same reasons for similar subscribers across retrains | Reported                      |
| Page load time                  | Usability of the dashboard                           | NFR-04 \[T\]                  |

### Tests

- **Unit tests (pytest):** CSV validation, feature functions, label creation, leakage test (no feature uses data after the prediction date).
- **API tests:** every endpoint, valid and invalid requests (FR-09).
- **End-to-end check:** upload a sample CSV, run scoring, see the at-risk list and a card (FR-02 to FR-07).
- **User check:** 5 test users read 3 subscriber cards and explain the risk (NFR-08).

### Measurement conditions

Fixed random seed, fixed dataset versions, one test machine (Intel Core i5-1135G7 @ 2.40 GHz, 8 GB RAM), results logged per commit.

# 10. Project management and risks

### Tools and process

- **Repository:** GitHub, new repository for this topic (the old AgroWatch repository stays, with a note in its README). Structure: docs/, diagrams/, src/, tests/, config/. <https://github.com/andronousss/churn-prediction-system>
- **Tasks:** YouTrack project DIP (https://andronousss.youtrack.cloud/projects/DIP); each task has an expected outcome, acceptance criteria and deadline; task ID in branch and commit names (e.g. DIP-23-csv-upload).
- **Branches:** work in task branches, merge to main through pull requests; the supervisor reviews selected significant changes.
- **Tags:** pre-defense-1, pre-defense-2, final-pre-defense.
- **Responsibilities:** individual project; all work by the student; review by the supervisor.

### Milestones

| **\#** | **Milestone**           | **Deliverables**                                                                        | **Date**                                            |
|--------|-------------------------|-----------------------------------------------------------------------------------------|-----------------------------------------------------|
| M1     | Analysis and design     | Proposal, literature review, comparisons, requirements, diagrams, prototype, interviews | TBD                                                 |
| M2     | Data and baselines      | Data pipeline, EDA, \[T\] thresholds fixed, baselines B0–B2                             | TBD                                                 |
| M3     | Models and explanations | LR / RF / CatBoost comparison, SHAP reasons                                             | TBD                                                 |
| M4     | Conference paper        | 4–6 page IEEE paper with first results                                                  | Before 24 Feb 2027 (submission deadline \[verify\]) |
| M5     | Application             | FastAPI + Streamlit, Docker, tests                                                      | TBD                                                 |
| M6     | Evaluation and thesis   | Final metrics, user check, thesis report                                                | TBD                                                 |

### Risks

| **Risk**                               | **Likelihood** | **Impact** | **Mitigation**                                                           |
|----------------------------------------|----------------|------------|--------------------------------------------------------------------------|
| KKBox data is too large for a laptop   | Medium         | Medium     | Use a sample of users; Parquet and chunked processing                    |
| Model does not beat the simple rule B1 | Medium         | High       | Report honestly; analyse why; add features; this is still a valid result |
| Data leakage inflates results          | Medium         | High       | Time-based splits and leakage tests (NFR-02)                             |
| Too few interview respondents          | Medium         | Medium     | Start early; use university contacts and online-school communities       |
| Scope grows (integrations, languages)  | High           | Medium     | Keep C-priority items for after M5                                       |
| Limited experience with the stack      | High           | Medium     | Small weekly tasks; learning plan; early prototype                       |

### Dependencies

Availability of public datasets (Kaggle, UCI/OU Analyse), supervisor review at checkpoints, interview respondents, conference deadlines.

# 11. Supervisor's feedback

**\[TO FILL: supervisor's feedback on this proposal\]**

| **\#** | **Comment**                                                                                         | **Decision / action taken**                      | **Where changed**     |
|--------|-----------------------------------------------------------------------------------------------------|--------------------------------------------------|-----------------------|
| 1      | Compute ML and SHAP offline and serve precomputed results (from AgroWatch review, still applicable) | Batch scoring job; API reads precomputed results | Sections 5, 7; NFR-04 |
| 2      | Keep Streamlit separate from FastAPI (from AgroWatch review)                                        | REST interaction between UI and backend          | Sections 5, 7         |
| 3      | Read the literature and write a table and synthesis (from AgroWatch review)                         | Analysis table and critical synthesis added      | Section 3             |
| 4      | \[TO FILL\]                                                                                         | \[TO FILL\]                                      | \[TO FILL\]           |

## Technologies (selected)

Python (pandas, scikit-learn, CatBoost, SHAP), Parquet, SQLite / PostgreSQL, FastAPI, Streamlit, pytest, Docker Compose. Rationale: [Section 5](#5-technology-comparison).

## Running and testing

The application (make data, make train, make app, docker compose up) is not built yet. The current code (dataset loader and baseline model) runs like this:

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
```

Experiment results are logged in [docs/experiments.md](docs/experiments.md).

### Repository structure

```
docs/         project documents and experiment log
diagrams/     context, use case and component diagrams (.drawio sources + .png)
prototype/    UI prototype screens (html/ and png/)
notebooks/    Jupyter notebooks with data analysis (EDA)
experiments/  experiments for the conference paper
src/          application source code (Python package `churn`)
tests/        automated tests
config/       configuration files (no secrets)
```

Datasets (`data/`), trained models and `.env` files are not stored in the repository (see `.gitignore`).

# References

Numbers match the literature table in Section 3. All pages accessed 12 Dec 2026.

1. L. Geiler, S. Affeldt, M. Nadif, "[A survey on machine learning methods for churn prediction](https://ideas.repec.org/p/hal/journl/hal-03824873.html)," *International Journal of Data Science and Analytics*, 2022, doi: 10.1007/s41060-022-00312-5.
2. M. Imani, H. R. Arabnia, "[Hyperparameter Optimization and Combined Data Sampling Techniques in Machine Learning for Customer Churn Prediction: A Comparative Analysis](https://doaj.org/article/9871a6bf8f1e4839a6c2a83d3747da15)," *Technologies*, vol. 11, no. 6, p. 167, 2023, doi: 10.3390/technologies11060167.
3. A. Sikri, R. Jameel, S. M. Idrees, H. Kaur, "[Enhancing customer retention in telecom industry with machine learning driven churn prediction](https://pmc.ncbi.nlm.nih.gov/articles/PMC11161656/)," *Scientific Reports*, vol. 14, 13097, 2024, doi: 10.1038/s41598-024-63750-0.
4. A. El Attar, M. El-Hajj, "[Explainable AI-driven customer churn prediction: a multi-model ensemble approach with SHAP-based feature analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC12929532/)," *Frontiers in Artificial Intelligence*, vol. 9, 2026.
5. J. Maan, H. Maan, "[Customer Churn Prediction Model using Explainable Machine Learning](https://arxiv.org/pdf/2303.00960)," *IJCST*, vol. 11, no. 1, 2023.
6. B. Gregory, "[Predicting Customer Churn: Extreme Gradient Boosting with Temporal Data](https://arxiv.org/pdf/1802.03396)," WSDM Cup 2018 Churn Challenge, 2018.
7. J. P. Equihua, H. Nordmark, M. Ali, B. Lausen, "[Modelling customer churn for the retail industry in a deep learning based sequential framework](https://pdf.arxiv.org/pdf/2304.00575)," arXiv:2304.00575, 2023 (preprint).
8. J. Kuzilek, M. Hlosta, Z. Zdrahal, "[Open University Learning Analytics dataset](https://pmc.ncbi.nlm.nih.gov/articles/PMC5704676)," *Scientific Data*, vol. 4, 170171, 2017, doi: 10.1038/sdata.2017.171.
9. S. Gunasekara, M. Saarela, "[Explainable AI in Education: Techniques and Qualitative Assessment](https://www.mdpi.com/2076-3417/15/3/1239)," *Applied Sciences*, vol. 15, no. 3, 1239, 2025, doi: 10.3390/app15031239.
10. M.-R. Borna, H. Saadat, A. T. Hojjati, E. Akbari, "[Analyzing click data with AI: implications for student performance prediction and learning assessment](https://www.frontiersin.org/articles/10.3389/feduc.2024.1421479/full)," *Frontiers in Education*, vol. 9, 2024, doi: 10.3389/feduc.2024.1421479.
11. S. M. Lundberg, S.-I. Lee, "[A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874)," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.
12. L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, A. Gulin, "[CatBoost: unbiased boosting with categorical features](https://arxiv.org/pdf/1706.09516)," in *NeurIPS*, 2018 \[verify author list\].
13. A. Gallo, "[The Value of Keeping the Right Customers](https://hbr.org/2014/10/the-value-of-keeping-the-right-customers)," *Harvard Business Review*, 29 Oct 2014.

Competitor pages: [ChartMogul](https://chartmogul.com/features), [Baremetrics](https://baremetrics.com/pricing), [ProfitWell Metrics](https://www.paddle.com/profitwell-metrics), [Amplitude Predictions](https://amplitude.com/docs/cdp/audiences/predictions), [ChurnZero on Capterra](https://www.capterra.com/p/157980/ChurnZero/pricing/), [Gainsight vs ChurnZero (ZoomInfo)](https://pipeline.zoominfo.com/sales/gainsight-vs-churnzero).
