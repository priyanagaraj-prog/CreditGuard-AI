"""Preprocessing pipeline and input validation.

Design decisions (documented for the README / interviews):

* V1..V28 are already PCA-transformed and roughly centred, so they pass
  through untouched.
* ``Amount`` is heavily right-skewed -> log1p, then RobustScaler (median/IQR,
  insensitive to the huge outliers).
* ``Time`` is *seconds since the first transaction in the file*. Using it raw
  would let a model memorise "when in the 2-day window" fraud happened, which
  cannot generalise. We only keep the cyclic 24-hour component
  (sin/cos of hours-since-start mod 24) and drop the raw value.
* Every statistic (imputer medians, scaler median/IQR) is learned inside a
  sklearn Pipeline, so it is fitted on training data only - no leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src import config

ENGINEERED_COLUMNS = config.PCA_COLUMNS + ["Amount_log", "hour_sin", "hour_cos"]


class InputValidationError(ValueError):
    """Raised for invalid transaction input; ``problems`` lists every issue."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


class FraudFeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless feature engineering: Time -> cyclic hour, Amount -> log1p."""

    def fit(self, X, y=None):
        self.n_features_in_ = len(config.FEATURE_COLUMNS)
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = X[config.PCA_COLUMNS].astype("float64").copy()
        out["Amount_log"] = np.log1p(X[config.AMOUNT_COLUMN].astype("float64").clip(lower=0))
        hour = (X[config.TIME_COLUMN].astype("float64") / 3600.0) % 24
        out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        return out[ENGINEERED_COLUMNS]

    def get_feature_names_out(self, input_features=None):
        return np.array(ENGINEERED_COLUMNS, dtype=object)


PREPROCESS_STEP_NAMES = ["features", "impute", "scale"]


def preprocessing_steps() -> list[tuple[str, object]]:
    """Fresh, unfitted (name, transformer) steps: features -> impute -> scale.

    Returned flat (not nested) because imbalanced-learn pipelines do not allow
    a Pipeline as an intermediate step. All steps emit pandas DataFrames.
    """
    scaler = ColumnTransformer(
        [("amount", RobustScaler(), ["Amount_log"])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    steps = [
        ("features", FraudFeatureBuilder()),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", scaler),
    ]
    for _, step in steps:
        step.set_output(transform="pandas")
    return steps


def build_preprocessor() -> Pipeline:
    """Standalone sklearn Pipeline of the preprocessing steps."""
    return Pipeline(preprocessing_steps())


def clean_training_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop rows without a label and exact duplicate rows (training only).

    Exact duplicates would otherwise leak between train/validation/test and
    inflate scores. The counts are returned so they can be reported.
    """
    rows_in = len(df)
    labelled = df.dropna(subset=[config.TARGET_COLUMN])
    null_target = rows_in - len(labelled)
    deduped = labelled.drop_duplicates()
    info = {
        "rows_in": rows_in,
        "null_target_removed": int(null_target),
        "duplicates_removed": int(len(labelled) - len(deduped)),
        "rows_out": int(len(deduped)),
    }
    out = deduped.reset_index(drop=True)
    out[config.TARGET_COLUMN] = out[config.TARGET_COLUMN].astype(int)
    return out, info


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[config.FEATURE_COLUMNS].copy(), df[config.TARGET_COLUMN].astype(int).copy()


def _rows(mask: pd.Series) -> str:
    idx = np.flatnonzero(mask.to_numpy()) + 1
    shown = ", ".join(str(i) for i in idx[:5])
    return shown + (", ..." if len(idx) > 5 else "")


def validate_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate raw transaction features for inference.

    Returns a NEW float64 frame with columns in canonical order; the input is
    never modified. Raises InputValidationError listing every problem found.
    """
    if not isinstance(df, pd.DataFrame):
        raise InputValidationError(["Input must be a table of transactions."])
    missing = [c for c in config.FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise InputValidationError([f"Missing required columns: {missing}"])
    if df.empty:
        raise InputValidationError(["No transactions provided."])

    raw = df[config.FEATURE_COLUMNS]
    numeric = raw.apply(pd.to_numeric, errors="coerce")
    problems: list[str] = []

    bad_type = raw.notna() & numeric.isna()
    for col in numeric.columns[bad_type.any().to_numpy()]:
        problems.append(f"'{col}' contains non-numeric values (rows {_rows(bad_type[col])})")
    empty = raw.isna()
    for col in numeric.columns[empty.any().to_numpy()]:
        problems.append(f"'{col}' has missing values (rows {_rows(empty[col])})")
    infinite = numeric.isin([np.inf, -np.inf])
    for col in numeric.columns[infinite.any().to_numpy()]:
        problems.append(f"'{col}' has infinite values (rows {_rows(infinite[col])})")

    t, a = numeric[config.TIME_COLUMN], numeric[config.AMOUNT_COLUMN]
    if (t < 0).any():
        problems.append(f"'Time' must be >= 0 (rows {_rows(t < 0)})")
    if (a < 0).any():
        problems.append(f"'Amount' must be >= 0 (rows {_rows(a < 0)})")
    if (a > config.MAX_AMOUNT).any():
        problems.append(f"'Amount' exceeds the allowed maximum {config.MAX_AMOUNT:g}")
    big = numeric[config.PCA_COLUMNS].abs() > config.MAX_ABS_PCA_VALUE
    for col in numeric[config.PCA_COLUMNS].columns[big.any().to_numpy()]:
        problems.append(f"'{col}' has implausibly large magnitude (rows {_rows(big[col])})")

    if problems:
        raise InputValidationError(problems)
    return numeric.astype("float64")
