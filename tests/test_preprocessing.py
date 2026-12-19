import numpy as np
import pandas as pd
import pytest

from src import config, imbalance
from src.preprocessing import (ENGINEERED_COLUMNS, InputValidationError, build_preprocessor,
                               clean_training_frame, validate_feature_frame)
from src.splitting import check_fraud_counts, chronological_split, stratified_split


def test_feature_builder_output_columns_and_no_raw_time(synthetic_df):
    X = synthetic_df[config.FEATURE_COLUMNS]
    out = build_preprocessor().fit_transform(X)
    assert sorted(out.columns) == sorted(ENGINEERED_COLUMNS)
    assert "Time" not in out.columns and "Amount" not in out.columns
    assert out.isna().sum().sum() == 0


def test_pca_features_are_not_rescaled(synthetic_df):
    X = synthetic_df[config.FEATURE_COLUMNS]
    out = build_preprocessor().fit_transform(X)
    np.testing.assert_allclose(out["V7"].to_numpy(), X["V7"].to_numpy())


def test_scaler_learns_only_from_training_data(synthetic_df):
    """No leakage: statistics come from the fit data, not from later data."""
    X = synthetic_df[config.FEATURE_COLUMNS]
    train, other = X.iloc[:2000], X.iloc[2000:].copy()
    other["Amount"] = other["Amount"] * 1000  # drastically different distribution
    pre = build_preprocessor().fit(train)
    center_before = pre.named_steps["scale"].named_transformers_["amount"].center_.copy()
    pre.transform(other)
    center_after = pre.named_steps["scale"].named_transformers_["amount"].center_
    np.testing.assert_array_equal(center_before, center_after)


def test_same_columns_for_training_and_prediction(synthetic_df):
    X = synthetic_df[config.FEATURE_COLUMNS]
    pre = build_preprocessor().fit(X.iloc[:1000])
    assert list(pre.transform(X.iloc[:1000]).columns) == list(pre.transform(X.iloc[1000:1010]).columns)


def test_missing_values_are_imputed_from_training_median(synthetic_df):
    X = synthetic_df[config.FEATURE_COLUMNS].copy()
    X.loc[3, "V2"] = np.nan
    out = build_preprocessor().fit_transform(X)
    assert out["V2"].isna().sum() == 0


def test_clean_training_frame_removes_duplicates_and_unlabelled(synthetic_df):
    df = pd.concat([synthetic_df.iloc[:50], synthetic_df.iloc[:5]], ignore_index=True)
    df.loc[0, "Class"] = np.nan
    cleaned, info = clean_training_frame(df)
    assert info["null_target_removed"] == 1
    assert info["duplicates_removed"] >= 4
    assert cleaned["Class"].isin([0, 1]).all()


# ------------------------------------------------------------ validation
def _row(**over):
    r = {c: 0.0 for c in config.FEATURE_COLUMNS}
    r.update(over)
    return pd.DataFrame([r])


def test_validate_accepts_good_input_and_does_not_mutate():
    df = _row(Amount=10.0)
    before = df.copy()
    out = validate_feature_frame(df)
    assert out.shape == (1, 30) and out.dtypes.eq("float64").all()
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("bad, fragment", [
    ({"Amount": -1.0}, "Amount"), ({"Time": -5.0}, "Time"),
    ({"V3": np.nan}, "missing"), ({"V3": np.inf}, "infinite"),
    ({"V3": "abc"}, "non-numeric"), ({"V3": 1e9}, "implausibly"),
])
def test_validate_rejects_bad_values(bad, fragment):
    with pytest.raises(InputValidationError) as exc:
        validate_feature_frame(_row(**bad))
    assert fragment in str(exc.value)


def test_validate_rejects_missing_columns_and_empty():
    with pytest.raises(InputValidationError):
        validate_feature_frame(_row().drop(columns=["V9"]))
    with pytest.raises(InputValidationError):
        validate_feature_frame(_row().iloc[0:0])


# --------------------------------------------------------------- splits
def test_stratified_split_is_disjoint_and_keeps_ratio(synthetic_df):
    s = stratified_split(synthetic_df, seed=1)
    idx = [set(s.X_train.index), set(s.X_val.index), set(s.X_test.index)]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])
    assert sum(len(i) for i in idx) == len(synthetic_df)
    overall = synthetic_df["Class"].mean()
    for y in (s.y_train, s.y_val, s.y_test):
        assert abs(y.mean() - overall) < 0.005
    assert check_fraud_counts(s) == []


def test_chronological_split_respects_time_order(synthetic_df):
    s = chronological_split(synthetic_df.sample(frac=1, random_state=0))  # shuffled input
    assert s.X_train["Time"].max() <= s.X_val["Time"].min()
    assert s.X_val["Time"].max() <= s.X_test["Time"].min()


def test_insufficient_fraud_is_reported(synthetic_df):
    df = synthetic_df.copy()
    df["Class"] = 0
    df.loc[:3, "Class"] = 1
    assert check_fraud_counts(stratified_split(df))


# ------------------------------------------------------------ imbalance
@pytest.mark.parametrize("strategy, expected", [
    ("none", []), ("class_weight", []), ("undersample", ["undersample"]),
    ("smote", ["smote"]), ("smote_under", ["smote", "undersample"])])
def test_sampler_steps(strategy, expected):
    assert [n for n, _ in imbalance.build_samplers(strategy)] == expected


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        imbalance.build_samplers("magic")


def test_smote_is_applied_only_when_fitting(synthetic_df):
    """Predict/transform must never resample: output rows == input rows."""
    from src.train import build_pipeline
    s = stratified_split(synthetic_df)
    pipe = build_pipeline("logistic_regression", "smote", {}, n_minority=int(s.y_train.sum()),
                          pos_weight=1.0, seed=0, n_jobs=1, quick=True)
    pipe.fit(s.X_train, s.y_train)
    assert len(pipe.predict_proba(s.X_val)) == len(s.X_val)
    assert len(pipe.predict(s.X_test)) == len(s.X_test)
