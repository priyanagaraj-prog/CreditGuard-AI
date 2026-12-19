import pandas as pd
import pytest

from database import history as db
from src import config
from src.predict import ModelNotAvailableError, PredictionEngine, decision_for, risk_category
from src.preprocessing import InputValidationError


@pytest.fixture()
def engine(trained_env):
    return PredictionEngine.load()


@pytest.fixture()
def sample(trained_env):
    return pd.read_csv(config.artifact_path("sample_transactions.csv"))


def test_engine_loads_and_reports_model(engine):
    assert engine.model_name and 0 < engine.threshold < 1


def test_single_prediction_schema_and_consistency(engine, sample):
    row = sample.iloc[0][config.FEATURE_COLUMNS].to_dict()
    r = engine.predict_one(row)
    assert {"reference_id", "prediction", "status", "fraud_probability", "risk_category",
            "decision", "threshold", "model_name", "explanation", "disclaimer"} <= set(r)
    assert 0.0 <= r["fraud_probability"] <= 1.0
    assert r["prediction"] == int(r["fraud_probability"] >= r["threshold"])
    assert r["risk_category"] == risk_category(r["fraud_probability"], r["threshold"])
    assert r["explanation"]["top_features"] and r["explanation"]["note"]


def test_batch_prediction_matches_row_by_row_and_keeps_input(engine, sample):
    frame = sample.copy()
    before = frame.copy()
    batch = engine.predict_frame(frame)
    assert len(batch) == len(sample)
    single = engine.predict_one(sample.iloc[2][config.FEATURE_COLUMNS].to_dict(), explain=False)
    assert batch[2]["fraud_probability"] == pytest.approx(single["fraud_probability"])
    pd.testing.assert_frame_equal(frame, before)  # input untouched
    assert len({r["reference_id"] for r in batch}) == len(batch)


def test_model_separates_classes_on_samples(engine, sample):
    """Predictions are real: fraud samples score higher on average than legitimate ones."""
    res = engine.predict_frame(sample)
    fraud = [r["fraud_probability"] for r, c in zip(res, sample["Class"]) if c == 1]
    legit = [r["fraud_probability"] for r, c in zip(res, sample["Class"]) if c == 0]
    assert sum(fraud) / len(fraud) > sum(legit) / len(legit)


@pytest.mark.parametrize("patch", [{"Amount": -5}, {"V1": float("nan")}, {"Time": "x"}])
def test_invalid_records_raise_validation_error(engine, sample, patch):
    row = sample.iloc[0][config.FEATURE_COLUMNS].to_dict() | patch
    with pytest.raises(InputValidationError):
        engine.predict_one(row)


def test_non_mapping_input_rejected(engine):
    with pytest.raises(InputValidationError):
        engine.predict_one([1, 2, 3])


def test_risk_categories_are_ordered():
    t = 0.4
    assert risk_category(0.5, t) == "High Risk"
    assert risk_category(0.25, t) == "Medium Risk"
    assert risk_category(0.05, t) == "Low Risk"
    assert decision_for("High Risk") == "Flag for Review"


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(ModelNotAvailableError):
        PredictionEngine.load(tmp_path / "nope.joblib", tmp_path / "nope.json")


def test_history_stores_no_features_and_can_be_cleared(trained_env, engine, sample):
    db.clear_history()
    results = engine.predict_frame(sample)
    assert db.add_predictions(results, source="test") == len(sample)
    rows = db.list_history(100)
    assert len(rows) == len(sample)
    assert set(rows[0]) == {"reference_id", "created_at", "source", "prediction", "status",
                            "fraud_probability", "risk_category", "model_name"}
    assert db.clear_history() == len(sample) and db.count() == 0
