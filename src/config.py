"""Central configuration for CreditGuard AI.

Every path, constant and threshold lives here so no other module hardcodes
them. Paths are always read as ``config.X`` at call time (never copied at
import time), which lets tests redirect them to temporary folders.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
DATABASE_DIR = PROJECT_ROOT / "database"

DATASET_PATH = Path(os.getenv("CREDITGUARD_DATASET", DATA_RAW_DIR / "creditcard.csv"))
HISTORY_DB_PATH = Path(os.getenv("CREDITGUARD_DB", DATABASE_DIR / "history.db"))

FINAL_MODEL_FILE = "final_model.joblib"
METADATA_FILE = "model_metadata.json"


def model_path(name: str = FINAL_MODEL_FILE) -> Path:
    return MODELS_DIR / name


def metadata_path() -> Path:
    return MODELS_DIR / METADATA_FILE


def artifact_path(name: str) -> Path:
    return ARTIFACTS_DIR / name


# -------------------------------------------------------------- dataset
KAGGLE_URL = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"

TARGET_COLUMN = "Class"
TIME_COLUMN = "Time"
AMOUNT_COLUMN = "Amount"
PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = [TIME_COLUMN] + PCA_COLUMNS + [AMOUNT_COLUMN]
EXPECTED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

# Facts about the official dataset, used ONLY to warn if a loaded file differs.
OFFICIAL_ROW_COUNT = 284_807
OFFICIAL_FRAUD_COUNT = 492

# Plausibility limits for inference-time validation (reject obvious garbage).
MAX_ABS_PCA_VALUE = 1e4
MAX_AMOUNT = 1e7

# ------------------------------------------------------- reproducibility
RANDOM_SEED = 42

# ------------------------------------------------------------ splitting
# 60 / 20 / 20 train / validation / test.
TEST_SIZE = 0.20
VAL_SIZE = 0.20
MIN_FRAUD_PER_SPLIT = 10

# ----------------------------------------------------- imbalance methods
# Ratios are minority:majority AFTER resampling (imbalanced-learn semantics).
SMOTE_RATIO = 0.1
UNDERSAMPLE_RATIO = 0.1
SMOTE_UNDER_RATIO = 0.5

# ---------------------------------------------------- models and tuning
MODEL_NAMES = ["logistic_regression", "decision_tree", "random_forest",
               "xgboost", "lightgbm"]
DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
}
DEFAULT_TUNING_ITERATIONS = 6

# ------------------------------------------------- threshold and risk
# Decision threshold is tuned on VALIDATION data by maximising F-beta.
# beta=1 balances precision and recall; beta=2 would favour recall.
THRESHOLD_BETA = float(os.getenv("THRESHOLD_BETA", 1.0))
# Risk bands are defined RELATIVE to the tuned threshold t:
#   High   : p >= t
#   Medium : p >= t * RISK_MEDIUM_FRACTION
#   Low    : otherwise
RISK_MEDIUM_FRACTION = float(os.getenv("RISK_MEDIUM_FRACTION", 0.5))

# --------------------------------------------------------------- API
MAX_BATCH_SIZE = 5000
API_VERSION = "1.0.0"
DISCLAIMER = ("Educational prototype. Scores are model outputs on an anonymised "
              "public dataset, not calibrated real-world fraud probabilities, "
              "and must not be used for real payment authorisation.")
