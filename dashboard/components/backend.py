"""Backend access for the dashboard.

If CREDITGUARD_API_URL is set and the API is healthy, every prediction goes
through the FastAPI service. Otherwise the dashboard loads the same trained
model in-process (this is what Streamlit Community Cloud uses). Either way the
predictions come from the real trained model - nothing is mocked.
"""
from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

from database import history as history_db
from src import config
from src.predict import ModelNotAvailableError, PredictionEngine
from src.preprocessing import InputValidationError

API_URL = os.getenv("CREDITGUARD_API_URL", "").rstrip("/")
TIMEOUT = 60


@st.cache_data(ttl=20, show_spinner=False)
def _api_healthy(url: str) -> bool:
    if not url:
        return False
    try:
        r = requests.get(f"{url}/health", timeout=3)
        return r.ok and bool(r.json().get("model_loaded"))
    except requests.RequestException:
        return False


def mode() -> str:
    return "api" if _api_healthy(API_URL) else "local"


@st.cache_resource(show_spinner=False)
def _engine(model_mtime: float) -> PredictionEngine:
    return PredictionEngine.load()


def local_engine() -> PredictionEngine:
    p = config.model_path()
    if not p.exists():
        raise ModelNotAvailableError("No trained model found. Run: python run.py train")
    return _engine(p.stat().st_mtime)


def model_available() -> bool:
    return mode() == "api" or config.model_path().exists()


def _raise_for(resp: requests.Response) -> None:
    if resp.status_code == 422:
        body = resp.json()
        problems = body.get("problems") or [str(d.get("msg")) + f" ({'.'.join(map(str, d.get('loc', [])))})"
                                             for d in body.get("detail", []) if isinstance(d, dict)]
        raise InputValidationError(problems or ["Invalid input"])
    if resp.status_code == 503:
        raise ModelNotAvailableError(resp.json().get("detail", "Model unavailable"))
    resp.raise_for_status()


def predict_one(record: dict, save_history: bool = True) -> dict:
    if mode() == "api":
        r = requests.post(f"{API_URL}/predict", json=record, timeout=TIMEOUT,
                          params={"save_history": save_history, "explain": True})
        _raise_for(r)
        return r.json()
    result = local_engine().predict_one(record, explain=True)
    if save_history:
        history_db.add_predictions([result], source="dashboard")
    return result


def predict_batch(df: pd.DataFrame, save_history: bool = False) -> list[dict]:
    if mode() == "api":
        from src.preprocessing import validate_feature_frame
        clean = validate_feature_frame(df)
        out = []
        for start in range(0, len(clean), config.MAX_BATCH_SIZE):
            chunk = clean.iloc[start:start + config.MAX_BATCH_SIZE]
            r = requests.post(f"{API_URL}/predict/batch", json={"transactions": chunk.to_dict("records")},
                              params={"save_history": save_history}, timeout=TIMEOUT * 3)
            _raise_for(r)
            out.extend(r.json()["results"])
        return out
    results = local_engine().predict_frame(df, explain=False)
    if save_history:
        history_db.add_predictions(results, source="dashboard-batch")
    return results


def get_history(limit: int = 50) -> list[dict]:
    if mode() == "api":
        try:
            return requests.get(f"{API_URL}/history", params={"limit": limit}, timeout=10).json()["items"]
        except requests.RequestException:
            return []
    return history_db.list_history(limit)


def clear_history() -> int:
    if mode() == "api":
        return requests.delete(f"{API_URL}/history", timeout=10).json().get("deleted", 0)
    return history_db.clear_history()
