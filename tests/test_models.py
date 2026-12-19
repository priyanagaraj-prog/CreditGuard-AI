import numpy as np
import pytest

from src import config, models as zoo
from src.evaluate import best_threshold, compute_metrics, curve_points
from src.splitting import stratified_split
from src.utils import load_json


@pytest.mark.parametrize("name", config.MODEL_NAMES)
def test_every_model_builds(name):
    est = zoo.make_estimator(name, quick=True)
    assert hasattr(est, "fit") and hasattr(est, "predict_proba")


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        zoo.make_estimator("neural_magic")


# -------------------------------------------------------------- metrics
def test_compute_metrics_known_values():
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.9, 0.3, 0.8, 0.4])
    m = compute_metrics(y, p, 0.5)
    assert m["confusion_matrix"] == {"tn": 3, "fp": 1, "fn": 1, "tp": 1}
    assert m["precision"] == pytest.approx(0.5) and m["recall"] == pytest.approx(0.5)
    assert m["accuracy"] == pytest.approx(4 / 6)


def test_best_threshold_maximises_f1_on_given_data():
    y = np.array([0, 0, 0, 0, 1, 1, 1])
    p = np.array([0.05, 0.1, 0.2, 0.55, 0.6, 0.7, 0.9])
    thr, f = best_threshold(y, p, beta=1.0)
    assert 0.2 < thr <= 0.6
    assert f == pytest.approx(compute_metrics(y, p, thr)["f1"])


def test_curve_points_are_bounded():
    c = curve_points(np.array([0, 1, 0, 1, 1, 0]), np.array([.1, .9, .4, .6, .3, .2]))
    assert min(c["pr"]["precision"]) >= 0 and max(c["roc"]["tpr"]) <= 1


# --------------------------------------------- training run (synthetic)
def test_training_produced_all_artifacts(trained_env):
    for f in ("final_model.joblib", "model_metadata.json"):
        assert (config.MODELS_DIR / f).exists()
    for name in config.MODEL_NAMES:
        assert (config.MODELS_DIR / "candidates" / f"{name}.joblib").exists()
    for f in ("metrics.json", "model_comparison.csv", "strategy_comparison.csv", "curves.json",
              "feature_importance.json", "sample_transactions.csv", "tuning_trials.csv"):
        assert config.artifact_path(f).exists(), f
    assert (config.REPORTS_DIR / "model_report.md").exists()


def test_all_models_and_strategies_were_compared(trained_env):
    import pandas as pd
    sc = pd.read_csv(config.artifact_path("strategy_comparison.csv"))
    assert set(sc["model"]) == set(config.MODEL_NAMES)
    assert set(sc["strategy"]) == {"none", "class_weight", "undersample", "smote", "smote_under"}


def test_reported_metrics_are_reproducible_from_saved_model(trained_env, synthetic_df):
    """No hardcoded results: recompute test metrics from the saved model."""
    import joblib
    meta, metrics = load_json(config.metadata_path()), load_json(config.artifact_path("metrics.json"))
    from src.preprocessing import clean_training_frame
    df, _ = clean_training_frame(synthetic_df)
    split = stratified_split(df, seed=meta["seed"])
    pipe = joblib.load(config.model_path())
    proba = pipe.predict_proba(split.X_test)[:, 1]
    fresh = compute_metrics(split.y_test, proba, meta["threshold"])
    stored = metrics["final"]["test"]
    for key in ("precision", "recall", "f1", "auprc", "roc_auc", "accuracy"):
        assert fresh[key] == pytest.approx(stored[key], abs=1e-9), key
    assert fresh["confusion_matrix"] == stored["confusion_matrix"]


def test_final_model_has_best_validation_auprc(trained_env):
    metrics = load_json(config.artifact_path("metrics.json"))
    best = max(metrics["models"].items(), key=lambda kv: kv[1]["validation"]["auprc"])[0]
    assert metrics["final"]["model"] == best


def test_threshold_was_tuned_on_validation_not_test(trained_env, synthetic_df):
    import joblib
    from src.preprocessing import clean_training_frame
    meta = load_json(config.metadata_path())
    df, _ = clean_training_frame(synthetic_df)
    split = stratified_split(df, seed=meta["seed"])
    pipe = joblib.load(config.model_path())
    thr_val, _ = best_threshold(split.y_val, pipe.predict_proba(split.X_val)[:, 1])
    assert thr_val == pytest.approx(meta["threshold"])


def test_split_sizes_and_fraud_counts_recorded(trained_env):
    split = load_json(config.metadata_path())["split"]
    assert all(split[p]["fraud"] >= config.MIN_FRAUD_PER_SPLIT for p in ("train", "val", "test"))
    total = sum(split[p]["rows"] for p in ("train", "val", "test"))
    assert split["val"]["rows"] / total == pytest.approx(config.VAL_SIZE, abs=0.01)


def test_chronological_robustness_ran(trained_env):
    assert load_json(config.artifact_path("metrics.json"))["robustness_chronological"]["status"] == "ok"


def test_training_fails_clearly_without_dataset(tmp_path):
    from src.data_loader import DatasetNotFoundError
    from src.train import run_training
    with pytest.raises(DatasetNotFoundError):
        run_training(tmp_path / "missing.csv", quick=True, log=lambda *a: None)
