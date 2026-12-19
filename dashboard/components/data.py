"""Cached readers for the artifacts produced by `run.py eda` / `run.py train`."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import config
from src.utils import load_json

NO_EDA = ("No dataset analysis found.", "Download the Kaggle dataset into data/raw/ and run:", "python run.py eda")
NO_MODEL = ("No trained model found.", "Train the models first (takes a while on the full dataset):", "python run.py train")


def _mtime(path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _json(path_str: str, mtime: float):
    from pathlib import Path
    return load_json(Path(path_str))


@st.cache_data(show_spinner=False)
def _csv(path_str: str, mtime: float):
    from pathlib import Path
    p = Path(path_str)
    return pd.read_csv(p) if p.exists() else None


def artifact_json(name: str):
    p = config.artifact_path(name)
    return _json(str(p), _mtime(p))


def artifact_csv(name: str):
    p = config.artifact_path(name)
    return _csv(str(p), _mtime(p))


def eda_summary():
    return artifact_json("eda_summary.json")


def metrics():
    return artifact_json("metrics.json")


def metadata():
    p = config.metadata_path()
    return _json(str(p), _mtime(p))
