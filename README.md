# CreditGuard AI - Intelligent Credit Card Fraud Detection and Risk Analysis

> **Status of results:** this repository ships **no trained models and no performance numbers**.
> Every metric is produced by running the code on the real Kaggle dataset
> (`python run.py all`) and is then written to `reports/model_report.md` and `artifacts/`.
> The README tables below are intentionally blank until you run it.

An end-to-end machine-learning project: data validation, EDA, imbalance handling (class weights,
undersampling, SMOTE), five classical models, validation-based threshold tuning, explainability,
a FastAPI backend, a seven-page Streamlit dashboard, SQLite prediction history and an automated test-suite.
It is an **educational prototype**, not a payment-authorisation system.

## Problem statement
Fraud is rare (about 0.17% of transactions in the dataset), so a model that always answers
"legitimate" is ~99.8% accurate yet useless. The project shows how to build and evaluate a detector
with metrics that suit rare events (precision, recall, F1, AUPRC) and without data leakage.

## Objectives
1. Validate and analyse the transaction data. 2. Handle extreme class imbalance correctly (resample **training data only**).
3. Compare Logistic Regression, Decision Tree, Random Forest, XGBoost and LightGBM.
4. Tune the decision threshold on validation data (never 0.5 by assumption; never on test data).
5. Serve real predictions with risk categories and explanations via API and dashboard.

## Dataset
[Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud):
284,807 transactions over two days, 492 fraud (0.172%). Columns: `Time`, `V1`-`V28` (anonymised PCA
components - they have **no** interpretable real-world meaning), `Amount`, `Class` (1 = fraud).
The file is not included (size/licence). Place it at `data/raw/creditcard.csv`.

## Architecture
```mermaid
flowchart LR
  CSV[data/raw/creditcard.csv] --> L[data_loader: validate]
  L --> EDA[eda.py] --> J1[artifacts/eda_summary.json]
  L --> P[preprocessing + split 60/20/20]
  P --> T[train.py: 5 models x 5 imbalance strategies, tuning, threshold on validation]
  T --> M[models/final_model.joblib + metadata]
  T --> J2[artifacts: metrics, curves, importance]
  M --> E[predict.py PredictionEngine]
  E --> API[FastAPI api/main.py] --> DB[(SQLite history)]
  E --> UI[Streamlit dashboard]
  API -. optional .-> UI
  J1 --> UI
  J2 --> UI
```
```
creditguard-ai/
├── src/            config, data_loader, preprocessing, splitting, imbalance, models,
│                   train, evaluate, explainability, predict, eda, utils
├── api/main.py     FastAPI service
├── dashboard/      app.py, pages/ (7 pages), components/ (theme, backend, data)
├── database/       SQLite history (no sensitive data)
├── notebooks/      01 EDA, 02 preprocessing, 03 imbalance, 04 training
├── tests/          pytest suite (data, preprocessing, models, prediction, API)
├── models/ artifacts/ reports/    generated outputs
└── run.py          CLI: check | eda | train | all | api | dashboard | test
```

## Machine-learning workflow
1. **Validate** columns, missing values, duplicates, invalid values, class balance (`src/data_loader.py`). It never fabricates data.
2. **Clean**: drop unlabeled rows and *exact duplicate rows* before splitting (otherwise identical rows leak across splits).
3. **Split** 60/20/20 train/validation/test. **Primary: stratified random** (each part keeps enough fraud for stable model selection). **Robustness: chronological** (train on past, test on future) for the selected configuration. Both check for a minimum number of fraud cases per part.
4. **Preprocess inside the pipeline** (fit on training data only): `V1-V28` untouched; `Amount` -> log1p + RobustScaler; `Time` -> sin/cos of hour-of-window (raw `Time` is dropped because "seconds since the first record" cannot generalise).
5. **Imbalance**: `none`, `class_weight`, `undersample`, `smote`, `smote_under`, all inside an imbalanced-learn `Pipeline`, so samplers run only during `fit`.
6. **Stage 1**: every model x strategy with default parameters, scored by validation AUPRC. **Stage 2**: random search per model with its best strategy. Hyper-parameters are never tuned on the test set.
7. **Selection**: highest validation AUPRC. **Threshold**: maximises F-beta (default beta=1, configurable via `THRESHOLD_BETA`) on validation.
8. **Test set is used once**, after selection, for all tuned models.
9. **Explainability**: model-native importance + TreeSHAP (or coefficient x value for logistic regression).

## Evaluation methodology
Accuracy never decides the winner. Reported: accuracy, precision, recall, F1, ROC-AUC, AUPRC, confusion matrix, classification report, ROC and PR curves.

| Term | Meaning |
|---|---|
| TP | fraud correctly flagged |
| TN | legitimate correctly passed |
| FP | legitimate wrongly flagged (annoyed customer, review cost) |
| FN | fraud missed (direct loss; usually the costlier error) |

Lowering the threshold raises recall and lowers precision; raising it does the opposite.

**Risk categories** are relative to the tuned threshold *t*: High = score >= t (flag for review), Medium = score >= 0.5 x t, Low otherwise (`RISK_MEDIUM_FRACTION`).
Scores are model outputs, **not calibrated real-world fraud probabilities**.

## Actual experimental results
Run `python run.py all`, then copy the numbers from `reports/model_report.md`. Nothing is pre-filled:

| Model | Strategy | Precision | Recall | F1 | AUPRC | ROC-AUC |
|---|---|---|---|---|---|---|
| _fill from your run_ | | | | | | |

## Installation (Windows PowerShell)
```powershell
cd creditguard-ai
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q                   # all tests should pass
python run.py check                   # reports whether the dataset is in place
```

## Execution
```powershell
# 1. put creditcard.csv in data\raw\
python run.py eda                     # ~1 min   -> artifacts/eda_summary.json, reports/eda_report.md, figures
python run.py train                   # full run -> models/, artifacts/, reports/model_report.md
#   quicker options:  python run.py train --n-iter 3     |  --models logistic_regression lightgbm
#   smoke test only:  python run.py train --quick   (results are NOT meaningful)
python run.py api                     # http://127.0.0.1:8000/docs
python run.py dashboard               # http://localhost:8501
```
Training time depends on your CPU: the Random Forest and SMOTE variants dominate. Use `--n-iter` / `--models` to shorten it.
The dashboard works with or without the API: if `CREDITGUARD_API_URL` is set and healthy it calls the API, otherwise it loads the same model locally.
```powershell
$env:CREDITGUARD_API_URL = "http://127.0.0.1:8000"; python run.py dashboard
```

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/` | service info |
| GET | `/health` | status and whether a model is loaded |
| GET | `/model-info` | selected model, strategy, threshold, parameters |
| POST | `/predict?explain=true&save_history=true` | one transaction (30 numeric fields) |
| POST | `/predict/batch` | `{"transactions": [...]}` up to 5,000 rows |
| GET | `/metrics` | stored evaluation results from the training run |
| GET / DELETE | `/history` | prediction history (no features stored) / clear it |

Invalid input -> `422` with a list of problems; no model -> `503`; unexpected error -> `500` without internals.
Unknown fields are rejected. **Never send real card numbers, CVVs, PINs or passwords** - the API has no fields for them.
```powershell
$body = @{Time=0; Amount=25} ; 1..28 | % { $body["V$_"] = 0.0 }
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body ($body | ConvertTo-Json)
```
(The all-zero example is an illustrative synthetic input, not a real transaction.)

## Dashboard pages
Executive Overview, Dataset Explorer, Model Lab, Transaction Analyzer, Batch Analysis, Fraud Insights, Project Information.
Pages show clear empty states until the EDA/training artifacts exist. Add screenshots to `docs/` after your first run and link them here.

## Deployment
* **Dashboard -> Streamlit Community Cloud.** Push the repo, create an app with main file `dashboard/app.py`; it uses `dashboard/requirements.txt`. Commit `models/final_model.joblib`, `models/model_metadata.json` and `artifacts/*` (all small enough unless Random Forest wins; see below). Set `CREDITGUARD_API_URL` in app secrets only if you deploy the API too.
* **API -> Render.** `render.yaml` is included (build `pip install -r requirements-api.txt`, start `uvicorn api.main:app --host 0.0.0.0 --port $PORT`, health check `/health`).
* **Model artifact size.** GitHub blocks files over 100 MB. Check `models/final_model.joblib`; if it is too large use Git LFS (`git lfs track "models/*.joblib"`), re-train with `--models` limited to smaller models, or host it as a GitHub Release asset and download it in the build step.
* **Version matching.** Serve with the same scikit-learn / xgboost / lightgbm versions used for training (see `models/model_metadata.json`), otherwise loading can fail.
* **History on hosted platforms.** SQLite on free tiers is ephemeral; history resets on restart. This is fine for a demo.

### Troubleshooting
| Problem | Fix |
|---|---|
| `Dataset not found` | download from Kaggle, place at `data/raw/creditcard.csv` |
| `No trained model found` / API 503 | run `python run.py train` |
| Model fails to load after upgrading packages | retrain, or pin the versions in `model_metadata.json` |
| Streamlit shows "empty state" cards | run `python run.py eda` and `python run.py train` |
| Training too slow | `--n-iter 2`, `--models logistic_regression lightgbm xgboost` |
| PowerShell blocks venv activation | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |

## Testing
`python -m pytest -q` covers data validation, preprocessing, leakage checks (scaler fitted on training data only, resampling never applied at predict time, split disjointness, chronological ordering), threshold tuning on validation only,
reproducibility of the stored metrics from the saved model, prediction schema and invalid input, batch prediction, history, and every API endpoint.
The tests train on a small **synthetic** stand-in with the same schema (`tests/conftest.py`). It exists only to exercise the code; no reported result ever comes from it.

## Limitations
* Only 492 fraud cases: metrics are noisy; small gaps between models are not conclusive.
* Two days of data from one source; real fraud drifts. The chronological check helps but cannot prove future performance.
* PCA features are anonymised: explanations show statistical influence, not real-world reasons or causes.
* Scores are uncalibrated; FP/FN costs are not modelled; not production banking software.

## Future enhancements
Real-time stream simulation, drift detection and retraining, Isolation Forest and autoencoder anomaly detection,
cost-sensitive thresholds, probability calibration, monitoring and alert management. These are **not** implemented in this release.

## GitHub
Repository name: `creditguard-ai`. Suggested description: *End-to-end credit card fraud detection on imbalanced data: scikit-learn, XGBoost, LightGBM, SMOTE, SHAP, FastAPI and Streamlit.*
Suggested topics: `machine-learning`, `fraud-detection`, `imbalanced-learn`, `smote`, `xgboost`, `lightgbm`, `shap`, `fastapi`, `streamlit`, `data-science`, `python`.
Add a `LICENSE` of your choice. The Kaggle dataset has its own licence; do not commit it.
