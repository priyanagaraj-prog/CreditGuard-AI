"""Dataset loading and validation for CreditGuard AI.

Design rules:
* Never fabricate or silently replace the real dataset.
* If the file is missing, raise a clear error explaining how to get it.
* Validation *reports* problems (it does not "fix" the data on its own).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src import config

logger = logging.getLogger(__name__)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when creditcard.csv is not at the expected location."""


class DatasetValidationError(ValueError):
    """Raised when the dataset is structurally unusable (e.g. wrong columns)."""


@dataclass
class ValidationReport:
    """Facts measured on the loaded dataset. Nothing here is hardcoded."""

    n_rows: int
    n_columns: int
    missing_columns: list[str]
    unexpected_columns: list[str]
    missing_values: int
    duplicate_rows: int
    invalid_values: dict[str, int]
    class_counts: dict[int, int]
    fraud_percentage: float
    warnings: list[str] = field(default_factory=list)

    @property
    def is_structurally_valid(self) -> bool:
        return not self.missing_columns

    def summary(self) -> str:
        lines = [
            f"Dimensions        : {self.n_rows:,} rows x {self.n_columns} columns",
            f"Missing values    : {self.missing_values:,}",
            f"Duplicate rows    : {self.duplicate_rows:,}",
            f"Invalid values    : {self.invalid_values or 'none'}",
            f"Class counts      : {self.class_counts}",
            f"Fraud percentage  : {self.fraud_percentage:.4f}%",
        ]
        lines += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


def missing_dataset_message(path: Path) -> str:
    return (
        f"Dataset not found at: {path}\n\n"
        "How to get it:\n"
        f"  1. Open {config.KAGGLE_URL} (free Kaggle account required).\n"
        "  2. Click 'Download' and extract the ZIP; it contains creditcard.csv (~150 MB).\n"
        f"  3. Place the file at: {config.DATA_RAW_DIR / 'creditcard.csv'}\n"
        "  4. Re-run the command.\n"
        "CreditGuard AI will not generate substitute data for training."
    )


def validate_dataframe(df: pd.DataFrame) -> ValidationReport:
    """Inspect a dataframe and return a ValidationReport.

    Raises DatasetValidationError only for problems that make the data
    unusable (missing required columns, non-binary target).
    """
    missing_cols = [c for c in config.EXPECTED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in config.EXPECTED_COLUMNS]
    if missing_cols:
        raise DatasetValidationError(
            f"Missing required columns: {missing_cols}. "
            f"Expected: {config.EXPECTED_COLUMNS}"
        )

    numeric = df[config.EXPECTED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    # Cells that were non-null originally but not numeric
    non_numeric = int((numeric.isna() & df[config.EXPECTED_COLUMNS].notna()).sum().sum())

    invalid: dict[str, int] = {}
    if non_numeric:
        invalid["non_numeric_cells"] = non_numeric
    inf_count = int(numeric.isin([float("inf"), float("-inf")]).sum().sum())
    if inf_count:
        invalid["infinite_values"] = inf_count
    neg_amount = int((numeric[config.AMOUNT_COLUMN] < 0).sum())
    if neg_amount:
        invalid["negative_amount"] = neg_amount
    neg_time = int((numeric[config.TIME_COLUMN] < 0).sum())
    if neg_time:
        invalid["negative_time"] = neg_time

    target = numeric[config.TARGET_COLUMN].dropna()
    bad_labels = sorted(set(target.unique()) - {0, 1})
    if bad_labels:
        raise DatasetValidationError(
            f"Target column '{config.TARGET_COLUMN}' must contain only 0/1; found {bad_labels}"
        )

    counts = {int(k): int(v) for k, v in target.value_counts().sort_index().items()}
    n_fraud = counts.get(1, 0)
    fraud_pct = 100.0 * n_fraud / len(df) if len(df) else 0.0

    warnings: list[str] = []
    if extra_cols:
        warnings.append(f"Unexpected extra columns will be ignored: {extra_cols}")
    if n_fraud == 0:
        warnings.append("No fraudulent examples present - supervised training is impossible.")
    if len(df) != config.OFFICIAL_ROW_COUNT or n_fraud != config.OFFICIAL_FRAUD_COUNT:
        warnings.append(
            "File differs from the official Kaggle dataset "
            f"({config.OFFICIAL_ROW_COUNT:,} rows, {config.OFFICIAL_FRAUD_COUNT} fraud). "
            "Results will not be comparable to published numbers."
        )

    return ValidationReport(
        n_rows=len(df),
        n_columns=df.shape[1],
        missing_columns=missing_cols,
        unexpected_columns=extra_cols,
        missing_values=int(df[config.EXPECTED_COLUMNS].isna().sum().sum()),
        duplicate_rows=int(df.duplicated().sum()),
        invalid_values=invalid,
        class_counts=counts,
        fraud_percentage=fraud_pct,
        warnings=warnings,
    )


def load_dataset(path: Path | str | None = None, validate: bool = True
                 ) -> tuple[pd.DataFrame, ValidationReport | None]:
    """Load creditcard.csv from disk.

    Returns (dataframe, report). The dataframe is returned exactly as read:
    duplicates and other issues are reported, not silently removed.
    """
    path = Path(path) if path else config.DATASET_PATH
    if not path.exists():
        raise DatasetNotFoundError(missing_dataset_message(path))
    if not path.is_file():
        raise DatasetNotFoundError(f"Expected a file but found a directory: {path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError(f"Dataset file is empty: {path}") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DatasetValidationError(f"Could not parse {path} as CSV: {exc}") from exc

    logger.info("Loaded %s rows x %s columns from %s", *df.shape, path)
    report = validate_dataframe(df) if validate else None
    return df, report


if __name__ == "__main__":  # quick manual check: python -m src.data_loader
    logging.basicConfig(level=logging.INFO)
    try:
        _, rep = load_dataset()
        print(rep.summary())
    except (DatasetNotFoundError, DatasetValidationError) as err:
        print(err)
        raise SystemExit(1)
