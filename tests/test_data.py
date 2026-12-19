"""Tests for dataset loading/validation.

NOTE: the frames below are tiny SYNTHETIC fixtures used only to test the
validator's logic. They are never used for training or reported results.
"""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_loader import (DatasetNotFoundError, DatasetValidationError,
                             load_dataset, validate_dataframe)


def make_fixture(n: int = 20, n_fraud: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=config.PCA_COLUMNS)
    df.insert(0, "Time", np.arange(n, dtype=float))
    df["Amount"] = rng.uniform(1, 100, size=n)
    df["Class"] = 0
    df.loc[:n_fraud - 1, "Class"] = 1
    return df


def test_missing_file_gives_helpful_error(tmp_path):
    with pytest.raises(DatasetNotFoundError) as exc:
        load_dataset(tmp_path / "nope.csv")
    assert "kaggle.com" in str(exc.value)
    assert "creditcard.csv" in str(exc.value)


def test_valid_fixture_reports_counts(tmp_path):
    p = tmp_path / "c.csv"
    make_fixture().to_csv(p, index=False)
    df, rep = load_dataset(p)
    assert rep.n_rows == 20 and rep.n_columns == 31
    assert rep.class_counts == {0: 18, 1: 2}
    assert rep.fraud_percentage == pytest.approx(10.0)
    assert rep.missing_values == 0
    # warns because it is not the official file
    assert any("official" in w for w in rep.warnings)
    # data returned untouched
    assert len(df) == 20


def test_missing_column_is_rejected():
    df = make_fixture().drop(columns=["V5"])
    with pytest.raises(DatasetValidationError):
        validate_dataframe(df)


def test_non_binary_target_is_rejected():
    df = make_fixture()
    df.loc[3, "Class"] = 2
    with pytest.raises(DatasetValidationError):
        validate_dataframe(df)


def test_detects_missing_duplicates_and_invalid():
    df = make_fixture()
    df.loc[5, "V1"] = np.nan
    df.loc[6, "Amount"] = -5.0
    df = pd.concat([df, df.iloc[[10]]], ignore_index=True)  # one duplicate
    rep = validate_dataframe(df)
    assert rep.missing_values == 1
    assert rep.duplicate_rows == 1
    assert rep.invalid_values["negative_amount"] == 1


def test_empty_file(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("")
    with pytest.raises(DatasetValidationError):
        load_dataset(p)


def test_loader_never_alters_data(tmp_path):
    df = make_fixture()
    p = tmp_path / "c.csv"
    df.to_csv(p, index=False)
    loaded, _ = load_dataset(p)
    assert loaded.shape == df.shape
