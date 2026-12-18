# FinTech Churn Intelligence

**Savings Account Churn Prediction & Retention Decision-Support System**

A local decision-support prototype for analyzing savings-account customer churn, generating calibrated churn risk estimates, and managing human-led retention workflows. It integrates a saved calibrated Logistic Regression pipeline with a seven-page Streamlit application and a MySQL 8.0 relational database.

> **Scope notice:** This repository contains a locally verified decision-support prototype for academic and technical evaluation. It is **not** a production-ready banking system, does not include authentication or role-based access control, and does not automate customer outreach or financial decisions. No software or dataset license is assigned without explicit owner approval.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Business Problem](#business-problem)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [System Architecture Diagram](#system-architecture-diagram)
- [Machine Learning Workflow](#machine-learning-workflow)
- [Dataset Overview](#dataset-overview)
- [Model Comparison](#model-comparison)
- [Final Model Performance](#final-model-performance)
- [Customer Risk Classification](#customer-risk-classification)
- [Database Architecture](#database-architecture)
- [Dashboard Screenshots](#dashboard-screenshots)
- [Project Folder Structure](#project-folder-structure)
- [Installation Instructions](#installation-instructions)
- [Environment Configuration](#environment-configuration)
- [MySQL Setup Instructions](#mysql-setup-instructions)
- [Required Local Artifact Placement](#required-local-artifact-placement)
- [Files Intentionally Excluded from Git](#files-intentionally-excluded-from-git)
- [Application Execution Commands](#application-execution-commands)
- [Automated Testing Instructions](#automated-testing-instructions)
- [Business Insights](#business-insights)
- [Project Limitations](#project-limitations)
- [Future Enhancements](#future-enhancements)
- [Documentation & Diagrams](#documentation--diagrams)

---

## Project Overview

FinTech Churn Intelligence operationalizes a pre-trained, sigmoid-calibrated Logistic Regression model exported from offline research into an interactive, database-backed local application. Rather than retraining models at runtime or mixing exploratory analytics with live predictions, the application enforces strict provenance separation across observed customer outcomes (`customers`), held-out historical test evaluations (`historical_test`), new application scoring (`live` and `batch`), and human-tracked retention work (`retention_actions`).

---

## Business Problem

In retail savings applications, customer attrition (`churn_90d`) is strongly imbalanced: across the **100,000** customer records in the supplied dataset, only **5,000 customers (5%)** churned while **95,000 (95%)** remained active. Under a 19:1 class imbalance, a naive majority-class baseline that predicts "no churn" for every customer achieves **95.00% accuracy** yet detects **0%** of churners. Effective churn decision-support therefore requires:

- Ranking and probability calibration tuned for minority-class detection rather than raw accuracy.
- Threshold-based risk stratification that separates low, medium, and high risk transparently.
- Guardrails against feature/target leakage, double preprocessing, unconfirmed database writes, and duplicate retention interventions.

---

## Project Objectives

1. Preserve and reuse the trained calibrated Logistic Regression pipeline (`models/best_model.joblib`) and authoritative configuration (`models/model_config.json`) without retraining or double preprocessing.
2. Enforce the exact 14-feature contract and configured risk boundaries (`0.065` and `0.13`) across single and batch inference.
3. Reproduce all 20,000 held-out test predictions from ID-aligned raw test inputs (`artifacts/prepared_data.joblib`).
4. Keep full-dataset observed analytics, validation tuning comparisons, and final held-out test metrics strictly separate.
5. Support validated single-customer lookup, 14-feature manual inference, and partial-validity batch CSV scoring with formula-safe exports.
6. Persist new predictions only upon explicit user confirmation and valid foreign-key linkage to existing MySQL customers.
7. Rank current customer risk using latest-per-customer SQL windowing and track retention work through a concurrency-safe lifecycle.

---

## Key Features

| Page | Module | Capabilities |
| --- | --- | --- |
| **Executive Overview** | [ui/overview.py](ui/overview.py) | Full-dataset observed churn KPIs (`100,000` customers, `5.00%` churn), separate `20,000`-customer historical test cohort summary, regional distribution, and saved model metrics. |
| **Customer Analytics** | [ui/customer_analytics.py](ui/customer_analytics.py) | Interactive filtering by `region`, `employment_type`, and `app_plan`; descriptive churn-rate breakdowns across demographics, tenure, payment failures, support tickets, inactivity, and savings features; formula-safe CSV export. |
| **Single Prediction** | [ui/single_prediction.py](ui/single_prediction.py) | Existing `customer_id` lookup or 14-feature manual input form; displays calibrated probability, binary class, risk tier, and recommended action; optional confirmed idempotent save to MySQL. |
| **Batch Prediction** | [ui/batch_prediction.py](ui/batch_prediction.py) | CSV template download, UTF-8 upload validation, row-level error reporting (`validation_errors.csv`), vectorized inference on valid rows, risk filtering, CSV download, and explicit save for linked MySQL customers. |
| **Risk Intelligence** | [ui/risk_intelligence.py](ui/risk_intelligence.py) | Source-separated view (`live`/`batch` vs. `historical_test`), SQL `ROW_NUMBER()` latest-prediction selection prior to filtering, risk/region/probability filters, ranked risk table, and CSV export. |
| **Model Performance** | [ui/model_performance.py](ui/model_performance.py) | Read-only display of final held-out test metrics, confusion matrix (`TN=18,251`, `FP=749`, `FN=763`, `TP=237`), validation model comparison, tuning comparison, threshold sweep (`0.13`), permutation importance, and consistency audit. |
| **Retention Management** | [ui/retention_management.py](ui/retention_management.py) | Create `Pending` retention actions (`Personalized outreach`, `Engagement follow-up`, `Payment support`, `Service follow-up`), update lifecycle statuses (`Pending` → `In Progress` / `Completed` / `Cancelled`), edit notes with optimistic-locking checks, and prevent duplicate active same-type actions. |

---

## Technology Stack

| Layer | Technology & Verified Version | Role in System |
| --- | --- | --- |
| **Runtime** | Python `3.12.10` | Application, services, validation, CLI scripts |
| **Presentation** | Streamlit `1.68.0` | Multipage UI (`st.Page` / `st.navigation`), resource/data caching, `AppTest` |
| **Visualization** | Plotly `7.2.0` | Interactive charts and confusion matrix |
| **ML & Numerics** | scikit-learn `1.6.1`, Joblib `1.6.0`, Pandas `2.3.3`, NumPy `2.2.6` | Serialized pipeline inference, metrics verification, tabular processing |
| **Database & ORM** | MySQL `8.0.46` (`8.0.16+` required), SQLAlchemy `2.0.59`, PyMySQL `1.2.4` | InnoDB persistence, window queries, transactions, row-level locks |
| **Configuration** | python-dotenv `1.2.4` | Local `.env` credential loading |
| **Testing** | Pytest `9.2.0` | Automated unit, MySQL integration, and Streamlit `AppTest` suite |

---

## System Architecture Diagram

The application uses a layered modular architecture separating the Streamlit UI, domain service logic, raw-input validation, read-only model/evaluation artifacts, CSV I/O utilities, and parameterized SQLAlchemy/PyMySQL persistence.

![System Architecture Diagram](../project-documentation/docs/diagrams/01_system_architecture.svg)

See also: [DFD Level 0](../project-documentation/docs/diagrams/03_dfd_level_0.svg) | [DFD Level 1](../project-documentation/docs/diagrams/04_dfd_level_1.svg) | [Use Case Diagram](../project-documentation/docs/diagrams/06_use_case_diagram.svg) | [Prediction Process Flowchart](../project-documentation/docs/diagrams/07_prediction_process_flowchart.svg) | [Retention Management Workflow](../project-documentation/docs/diagrams/08_retention_management_workflow.svg)

---

## Machine Learning Workflow

Model development was performed offline in Google Colab (`notebook/churn_prediction.ipynb`), while the local Streamlit application executes online inference only against the immutable serialized artifacts.

![Machine Learning Workflow](../project-documentation/docs/diagrams/02_ml_workflow.svg)

Key pipeline properties:
- **No data leakage:** `customer_id`, `churn_90d`, and the source `risk_segment` column are excluded from the 14 model features.
- **No double preprocessing:** `models/best_model.joblib` wraps the fitted `ColumnTransformer` (median imputation + `StandardScaler` for 9 numerical features; most-frequent imputation + dense `OneHotEncoder(handle_unknown='ignore')` for 3 categorical features; passthrough for 2 binary flags) inside `CalibratedClassifierCV(method='sigmoid', cv=3)`. Application code validates raw inputs and passes the exact 14 columns once.
- **Reproducibility reference:** Exact historical test verification in [scripts/verify_model.py](scripts/verify_model.py) uses original un-imputed `X_test_raw` from `artifacts/prepared_data.joblib`, reproducing all `20,000` saved probabilities within `atol=1e-8, rtol=1e-6` (max absolute difference `1.11e-16`).

---

## Dataset Overview

- **Total customers:** **100,000** unique customer records (`17` columns in `data/cleaned_fintech_customers.csv`).
- **Observed target (`churn_90d`):** **5,000** churned (`5%`) and **95,000** non-churned (`95%`), a 19:1 class imbalance.
- **Stratified split (`64 / 16 / 20`, `random_state=42`):**
  - Training subset: **64,000** rows (`3,200` churn, `5%`)
  - Validation subset: **16,000** rows (`800` churn, `5%`)
  - Held-out test subset: **20,000** rows (`1,000` churn, `5%`)
- **Exact 14 model input features (ordered by `models/model_config.json`):**
  1. `age`, 2. `region`, 3. `employment_type`, 4. `annual_income_inr`, 5. `account_tenure_months`, 6. `app_plan`, 7. `monthly_transactions`, 8. `monthly_spend_inr`, 9. `average_balance_inr`, 10. `failed_payments_6m`, 11. `support_tickets_6m`, 12. `days_since_last_login`, 13. `has_savings_goal`, 14. `auto_save_enabled`.

Detailed field definitions and pre-imputation missingness statistics are documented in [DATA_DICTIONARY.md](../project-documentation/docs/DATA_DICTIONARY.md).

---

## Model Comparison

Seven baseline algorithms were evaluated on the **16,000-row validation split** (`outputs/model_comparison.csv`) and ranked by **PR-AUC (Average Precision)** due to the 5% positive-class prevalence:

| Model (Validation Split) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC (AP) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | 0.6958 | 0.0980 | 0.6200 | 0.1693 | 0.7240 | **0.1623** |
| XGBoost | 0.7413 | 0.1033 | 0.5438 | 0.1737 | 0.7082 | 0.1553 |
| LightGBM | 0.7536 | 0.1049 | 0.5213 | 0.1746 | 0.7036 | 0.1510 |
| Extra Trees | 0.8086 | 0.1161 | 0.4275 | 0.1825 | 0.6868 | 0.1431 |
| Random Forest | 0.9309 | 0.2039 | 0.1313 | 0.1597 | 0.6924 | 0.1320 |
| Decision Tree | 0.6440 | 0.0778 | 0.5638 | 0.1367 | 0.6336 | 0.1128 |
| Dummy Classifier (Majority) | 0.9500 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0500 |

`RandomizedSearchCV` (3-fold `StratifiedKFold`, `average_precision` scoring) evaluated tuned Logistic Regression (`AP = 0.1621`) and tuned XGBoost (`AP = 0.1593`). Because untuned Logistic Regression (`C=1.0`, `class_weight='balanced'`, `lbfgs`) achieved the highest validation AP (`0.162257`), it was selected, calibrated with `CalibratedClassifierCV(method='sigmoid', cv=3)` (improving validation Brier loss from `0.2021` to `0.0452`), and threshold-tuned on validation F1 to `0.13`.

---

## Final Model Performance

- **Best model:** Calibrated Logistic Regression (`models/best_model.joblib`)
- **Classification threshold:** `0.13` (applied via `predict_proba()[:, 1] >= 0.13`)
- **Held-out test cohort:** `20,000` customers (`1,000` actual churners, `19,000` non-churners)

| Final Held-Out Test Metric | Value | Source |
| --- | ---: | --- |
| **Accuracy** | **92.44%** (`0.9244`) | `outputs/final_model_performance.csv` / `model_config.json` |
| **Precision** | **24.04%** (`0.2404`) | `outputs/final_model_performance.csv` / `model_config.json` |
| **Recall** | **23.70%** (`0.2370`) | `outputs/final_model_performance.csv` / `model_config.json` |
| **F1-Score** | **23.87%** (`0.2387`) | `outputs/final_model_performance.csv` / `model_config.json` |
| **ROC-AUC** | **0.7389** | `outputs/final_model_performance.csv` / `model_config.json` |
| **Average Precision (PR-AUC)** | **0.1781** | `outputs/final_model_performance.csv` / `model_config.json` |

**Confusion Matrix (`N = 20,000`):** `TN = 18,251`, `FP = 749`, `FN = 763`, `TP = 237`.

### Why the 95% Majority-Class Accuracy Baseline Makes Accuracy Misleading

Because **95%** of customers in the dataset do not churn, a trivial classifier that predicts "no churn" (`0`) for every single customer achieves **95.00% accuracy** — higher than the deployed model's **92.44% accuracy**. However, that baseline has **0.00% recall** and **0.00 precision**, identifying **0 of 1,000** actual churners and providing zero business utility for retention teams. By contrast, at threshold `0.13`, the calibrated Logistic Regression model identifies **237 of 1,000** churners (`23.70%` recall) with `24.04%` precision, an `F1-score` of `23.87%`, `ROC-AUC` of `0.7389`, and `Average Precision` of `0.1781` (more than `3.5x` the `0.05` random/prevalence baseline).

---

## Customer Risk Classification

Thresholds are loaded strictly from `models/model_config.json` and cannot be altered in the UI:

| Churn Probability (`p`) | Risk Category | Predicted Class | Recommended Action | Historical Test Cohort (`20,000`) |
| --- | --- | :---: | --- | ---: |
| `p < 0.065` | **Low Risk** | `0` | Maintain regular engagement and monitor activity | 15,798 |
| `0.065 <= p < 0.13` | **Medium Risk** | `0` | Offer targeted engagement and monitor activity | 3,216 |
| `p >= 0.13` | **High Risk** | `1` | Review customer needs and consider personalized retention outreach | 986 |

---

## Database Architecture

MySQL `8.0` (`fintech_churn_db`, InnoDB, `utf8mb4_bin`) stores three tables defined in [database/schema.sql](database/schema.sql):

![Entity Relationship Diagram](../project-documentation/docs/diagrams/05_entity_relationship_diagram.svg)

- **`customers`:** 17 columns, PK `customer_id`, secondary index `ix_customers_region_plan (region, app_plan)`.
- **`predictions`:** Auto-increment PK `prediction_id`, FK `customer_id`, `prediction_source ENUM('historical_test','live','batch')`, unique natural key `uq_prediction_import (customer_id, model_version, prediction_source, source_record_key)` preventing duplicate writes, unique `uq_prediction_customer (prediction_id, customer_id)`, and `CHECK (prediction_source = 'historical_test' OR prediction_timestamp IS NOT NULL)`. Historical test timestamps intentionally remain `NULL`; application predictions record UTC timestamps.
- **`retention_actions`:** Auto-increment PK `action_id`, FK `customer_id`, composite FK `(prediction_id, customer_id)` preventing cross-customer prediction links, unique `action_key`, `status ENUM('planned','in_progress','completed','cancelled')` (displayed as `Pending`, `In Progress`, `Completed`, `Cancelled`), and a `STORED GENERATED` column `active_customer_id` with unique key `uq_active_retention (active_customer_id, action_type)` preventing duplicate active same-type actions per customer.

---

## Dashboard Screenshots

Actual UI screenshots are **not** included in this repository (to avoid exposing individual customer rows or unredacted local session snapshots). The placeholders below indicate what should be captured with customer IDs and notes redacted prior to any public presentation:

- **Screenshot Placeholder S1 — Executive Overview:** Full-dataset KPIs (`100,000` customers / `5.00%` churn) clearly separated from the `20,000`-customer historical test cohort.
- **Screenshot Placeholder S2 — Customer Analytics:** Segment filters, cohort sample counts (`n=...`), and descriptive churn-rate charts (table identifiers hidden).
- **Screenshot Placeholder S3 — Single Prediction:** 14-feature form / lookup preview with probability, risk category, limitation notice, and explicit save confirmation checkbox.
- **Screenshot Placeholder S4 — Batch Prediction:** Validation summary (uploaded/valid/rejected counts), risk distribution chart, and confirmed linked-row save notice.
- **Screenshot Placeholder S5 — Risk Intelligence:** Cohort selector (`live`/`batch` vs. `historical_test`), filters, and ranked predictions (customer IDs redacted).
- **Screenshot Placeholder S6 — Model Performance:** Held-out test KPIs, confusion matrix, validation/tuning comparisons, threshold curve at `0.13`, and permutation importance.
- **Screenshot Placeholder S7 — Retention Management:** Action status KPIs, creation form, and concurrency-guarded lifecycle update controls (notes/IDs redacted).

---

## Project Folder Structure

```text
fintech-churn-intelligence/
├── app.py                              # Streamlit entrypoint & 7-page navigation
├── requirements.txt                    # Direct pinned dependencies
├── requirements-lock.txt               # Full verified environment snapshot (Python 3.12.10)
├── .env.example                        # Placeholder MySQL configuration template
├── .gitignore                          # Excludes secrets, data, models, reports, caches, IDE files
├── README.md                           # Code repository overview & setup guide
├── .streamlit/
│   └── config.toml                     # Light navy/blue theme & loopback defaults
├── database/
│   ├── schema.sql                      # MySQL 8.0 DDL (3 InnoDB tables, constraints, indexes)
│   ├── connection.py                   # SQLAlchemy + PyMySQL engine & setup helper
│   └── repository.py                   # Idempotent bulk import, prediction writes, risk/action repos
├── services/
│   ├── model_service.py                # Model/config loading, predict_proba, raw-test verification
│   ├── prediction_service.py           # Existing/manual/batch prediction & SHA-256 idempotent save
│   ├── analytics_service.py            # Customer filtering, segment aggregation, safe CSV export
│   ├── evaluation_service.py           # Saved CSV/config consistency checks & tuning pairs
│   └── retention_service.py            # Source separation, validation, lifecycle status mapping
├── utils/
│   ├── validators.py                   # FeatureValidator, validate_customer_id, batch partitioning
│   └── csv_io.py                       # Strict UTF-8 CSV reader & spreadsheet-safe CSV export
├── ui/
│   ├── components.py                   # Shared KPI cards, Plotly bar charts, risk palette, notices
│   ├── data.py                         # Resource/data caches (read-only)
│   ├── prediction_common.py            # Shared prediction UI state, eligible ID checks, batch prep
│   ├── overview.py                     # Page 1: Executive Overview
│   ├── customer_analytics.py           # Page 2: Customer Analytics
│   ├── single_prediction.py            # Page 3: Single Prediction
│   ├── batch_prediction.py             # Page 4: Batch Prediction
│   ├── risk_intelligence.py            # Page 5: Risk Intelligence
│   ├── model_performance.py            # Page 6: Model Performance
│   └── retention_management.py         # Page 7: Retention Management
├── scripts/
│   ├── setup_database.py               # Create fintech_churn_db & tables
│   ├── migrate_retention.py            # Idempotent retention lifecycle/uniqueness migration
│   ├── import_data.py                  # Load 100k customers & 20k historical predictions
│   ├── verify_model.py                 # Reproduce 20k raw test predictions against X_test_raw
│   └── audit_prediction_consistency.py # Compare raw-test vs. cleaned-CSV inference
├── tests/                              # Automated unit, MySQL integration & Streamlit AppTest suite
├── models/
│   └── model_config.json               # Tracked feature contract, thresholds & test metrics
│   # Excluded from Git: models/best_model.joblib
├── data/                               # Excluded from Git: cleaned_fintech_customers.csv
├── outputs/                            # Excluded from Git: customer_risk_report.csv & eval CSVs
├── artifacts/                          # Excluded from Git: prepared_data.joblib, preprocessor.joblib
├── reports/                            # Excluded from Git: ydata-profiling HTML reports
└── runtime/                            # Excluded from Git except .gitkeep

# Separated outside the coding directory:
../project-documentation/
├── PROJECT_AUDIT.md                    # Comprehensive end-to-end verification audit record
├── docs/                               # Reports, manuals, data dictionary, viva guide & diagrams/
└── presentation/                       # 20-slide PPTX deck, speaker notes & presentation script
```

---

## Installation Instructions

> **Important:** A fresh Git clone of this repository is **not immediately runnable** on its own because customer datasets, customer-level prediction reports, binary Joblib model artifacts, and `.env` credentials are intentionally excluded from Git. You must obtain and place the required local artifacts (see [Required Local Artifact Placement](#required-local-artifact-placement)) before running the setup scripts or launching the app.

Use **Python 3.12** (verified with `3.12.10`) and **MySQL 8.0.16+** (verified with `8.0.46`).

```powershell
# 1. Create and activate a Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
# Or direct dependencies only:
# .\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Verify dependency consistency
.\.venv\Scripts\python.exe -m pip check
```

*(Note: `requirements-lock.txt` captures the verified Windows Python 3.12.10 environment without cryptographic package hashes; wheel availability should be checked if installing on another OS.)*

---

## Environment Configuration

Create `.env` from `.env.example` (never commit `.env` to Git):

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

`.env.example` contains placeholders only:

```dotenv
# Copy to .env; never commit credentials.
DB_HOST=localhost
DB_PORT=3306
DB_NAME=fintech_churn_db
DB_USER=
DB_PASSWORD=
```

Edit `.env` locally with your local MySQL username and password. `DB_NAME` must remain `fintech_churn_db`.

---

## MySQL Setup Instructions

Ensure your local MySQL 8.0+ server is running. The setup account requires `CREATE`, `SELECT`, `INSERT`, `UPDATE`, `REFERENCES`, `INDEX` (and `ALTER` for migration) privileges on `fintech_churn_db`. Once local artifacts are placed, run:

```powershell
.\.venv\Scripts\python.exe scripts/setup_database.py
.\.venv\Scripts\python.exe scripts/migrate_retention.py
.\.venv\Scripts\python.exe scripts/import_data.py
```

These commands are idempotent: `import_data.py` validates counts (`100,000` customers and `20,000` historical test rows) and performs `1,000`-row transactional upserts without duplicating records or auto-scoring the remaining `80,000` customers.

---

## Required Local Artifact Placement

Original datasets, trained Joblib binaries, evaluation CSVs, and profiling HTML reports are excluded from Git for data privacy and artifact size hygiene. Authorized collaborators should obtain the verified local export package from the authorized project owner / Google Colab export archive and place the files at these exact paths relative to the repository root:

```text
data/cleaned_fintech_customers.csv       # Required for validation schema & DB import
models/best_model.joblib                 # Required for inference & SHA-256 provenance (trusted local artifact only)
outputs/customer_risk_report.csv         # Required for historical DB import & evaluation audit
outputs/final_model_performance.csv      # Required for Overview & Model Performance pages
outputs/model_comparison.csv             # Required for Model Performance page
outputs/tuned_model_comparison.csv       # Required for Model Performance page
outputs/threshold_analysis.csv           # Required for Model Performance page
outputs/feature_importance.csv           # Required for Model Performance page
artifacts/prepared_data.joblib           # Required for scripts/verify_model.py (X_test_raw reproduction)
```

*(Only load `.joblib` files from trusted local project exports.)*

---

## Files Intentionally Excluded from Git

The `.gitignore` rules exclude:
- **Credentials & secrets:** `.env`, `.env.*` (except `.env.example`), `.streamlit/secrets.toml`, `*.pem`, `*.key`
- **Python environments & caches:** `.venv/`, `venv/`, `env/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.coverage`, `htmlcov/`
- **Customer datasets & reports:** `/data/`, `/outputs/`, `/reports/`, `/exports/`, `*.csv.gz`, `*.parquet`, `*.tmp`
- **Database dumps & backups:** `*.sql.gz`, `*.dump`, `*.bak`, `*dump*.sql`, `/backups/`
- **Large binary & preprocessing artifacts:** `/artifacts/`, `/models/*.joblib`, `/models/*.pkl`
- **Notebooks with saved cell outputs:** `*.ipynb`, `.ipynb_checkpoints/`
- **Runtime outputs & logs:** `/runtime/*` (preserving `/runtime/.gitkeep`), `*.log`
- **IDE & OS files:** `.vscode/`, `.idea/`, `*.swp`, `*.swo`, `.DS_Store`, `Thumbs.db`

---

## Application Execution Commands

Start the Streamlit application bound to local loopback (`127.0.0.1`):

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open **http://127.0.0.1:8501** in your browser (use `--server.port 8502` if port `8501` is occupied).

---

## Automated Testing Instructions

`PROJECT_AUDIT.md` records **68 passed tests in 38.76 seconds** (`RUN_MYSQL_TESTS=1`, 0 failures, 0 skipped) on the verified baseline instance.

### Safe Read-Only Verification (Does Not Mutate Database Records)

```powershell
# Run non-mutating unit, validation, model, and AppTest checks (skipping retention write tests)
.\.venv\Scripts\python.exe -m pytest -q --ignore=tests/test_retention.py

# Verify 20,000 held-out predictions against artifacts/prepared_data.joblib (X_test_raw)
.\.venv\Scripts\python.exe scripts/verify_model.py

# Optional: compare raw-test inference vs. imputed cleaned CSV
.\.venv\Scripts\python.exe scripts/audit_prediction_consistency.py
```

### Full Integration Suite (Run Only on an Isolated Prototype Database)

Some tests in `tests/test_database.py`, `tests/test_prediction_service.py`, and `tests/test_retention.py` perform transactional writes/rollbacks or re-run the idempotent historical import. Run the full suite only against an isolated prototype database:

```powershell
$env:RUN_MYSQL_TESTS = '1'
.\.venv\Scripts\python.exe -m pytest -q
Remove-Item Env:RUN_MYSQL_TESTS
```

---

## Business Insights

Validation-set permutation importance (`outputs/feature_importance.csv`, 5 repeats scored by Average Precision) shows the largest mean AP decreases when permuting:

1. `failed_payments_6m` (`0.0686`)
2. `account_tenure_months` (`0.0416`)
3. `support_tickets_6m` (`0.0333`)
4. `days_since_last_login` (`0.0140`)
5. `auto_save_enabled` (`0.0089`)

Observed descriptive churn rates across `100,000` customers show higher observed churn among `Basic` plan users (`5.17%`) compared with `Premium` plan users (`4.16%`), and slightly higher churn in `Rural` (`5.39%`) vs. `Metro` (`4.89%`). These patterns motivate prioritizing payment-failure resolution, early-tenure onboarding, and support follow-ups for human review, though they are **associational**, not causal proofs.

---

## Project Limitations

- **Limited recall (`23.70%`):** At threshold `0.13`, `763` of `1,000` held-out churners are missed; a `Low Risk` estimate never guarantees retention.
- **No causal or financial ROI claims:** Completed retention actions measure workflow completion, not prevented churn, saved revenue, or customer lifetime value.
- **Data provenance limits:** Upstream data publisher, observation dates, and exact operational `churn_90d` policy are unverified; notebook age-cleaning provenance has documented discrepancies (`PROJECT_REPORT.md` Section 10).
- **Prototype security & scalability:** No user authentication, RBAC, immutable action-change audit log, or multi-user load testing; analytics loads `100,000` customer rows in memory and must stay bound to loopback.

---

## Future Enhancements

- Establish verified data lineage, observation timestamps, and controlled A/B or causal intervention outcome tracking.
- Add threshold optimization incorporating verified intervention costs, outreach capacity, and fairness/subgroup drift monitoring.
- Implement authentication/RBAC, append-only audit event logging, server-side pagination for larger customer volumes, and automated backup/restore drills before any external deployment.

---

## Documentation & Diagrams

- [Technical Diagrams Index](../project-documentation/docs/diagrams/README.md) (`../project-documentation/docs/diagrams/01`–`08` in `.mmd`, `.svg`, and `.png`)
- [Academic & Technical Project Report](../project-documentation/docs/PROJECT_REPORT.md)
- [Technical Documentation](../project-documentation/docs/TECHNICAL_DOCUMENTATION.md)
- [Data Dictionary](../project-documentation/docs/DATA_DICTIONARY.md)
- [User Manual](../project-documentation/docs/USER_MANUAL.md)
- [Testing Report](../project-documentation/docs/TESTING_REPORT.md)
- [Viva Preparation Guide (100 Q&As)](../project-documentation/docs/VIVA_PREPARATION.md)
- [Project Audit](../project-documentation/PROJECT_AUDIT.md)
- [GitHub Pre-Push Checklist](../project-documentation/docs/GITHUB_CHECKLIST.md)
- [Presentation Deck](../project-documentation/presentation/FinTech_Churn_Prediction_Presentation.pptx)
