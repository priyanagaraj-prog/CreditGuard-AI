"""Shared fixtures.

IMPORTANT: ``make_synthetic_creditcard`` produces a SYNTHETIC stand-in with the
same schema as the Kaggle file. It exists only so that the test-suite can
exercise the code without the 150 MB real dataset. Nothing trained on it is
ever shipped, and no reported result comes from it.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import config


def make_synthetic_creditcard(n: int = 8000, fraud_rate: float = 0.03, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    # guarantee fraud cases in both the early and the late part of the timeline
    y[rng.choice(n // 5, 25, replace=False)] = 1
    y[rng.choice(np.arange(4 * n // 5, n), 25, replace=False)] = 1
    V = rng.normal(size=(n, 28))
    V[y == 1, 3] += 2.5
    V[y == 1, 13] -= 3.0
    V[y == 1, 10] += 1.5
    df = pd.DataFrame(V, columns=config.PCA_COLUMNS)
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_800, n)))
    df["Amount"] = np.where(y == 1, rng.lognormal(3.5, 1.2, n), rng.lognormal(3.0, 1.1, n)).round(2)
    df["Class"] = y
    return df


@pytest.fixture(scope="session")
def synthetic_df():
    return make_synthetic_creditcard()


@pytest.fixture(scope="session")
def trained_env(tmp_path_factory, synthetic_df):
    """Train quickly on synthetic data inside temporary folders."""
    from src.train import run_training

    root = tmp_path_factory.mktemp("creditguard")
    csv = root / "creditcard.csv"
    synthetic_df.to_csv(csv, index=False)
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "DATASET_PATH", csv)
    mp.setattr(config, "MODELS_DIR", root / "models")
    mp.setattr(config, "ARTIFACTS_DIR", root / "artifacts")
    mp.setattr(config, "REPORTS_DIR", root / "reports")
    mp.setattr(config, "HISTORY_DB_PATH", root / "history.db")
    metrics = run_training(csv, quick=True, n_iter=1, n_jobs=2, log=lambda *a, **k: None)
    yield SimpleNamespace(root=root, csv=csv, metrics=metrics)
    mp.undo()
