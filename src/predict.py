"""Prediction engine: validate -> preprocess -> model -> threshold -> risk."""
from __future__ import annotations

import uuid
from pathlib import Path

import joblib
import pandas as pd

from src import config, explainability
from src.preprocessing import InputValidationError, validate_feature_frame
from src.utils import load_json

__all__ = ["PredictionEngine", "ModelNotAvailableError", "InputValidationError",
           "risk_category", "decision_for"]


class ModelNotAvailableError(RuntimeError):
    """The trained model or its metadata is missing or unreadable."""


def risk_category(probability: float, threshold: float,
                  medium_fraction: float = config.RISK_MEDIUM_FRACTION) -> str:
    if probability >= threshold:
        return "High Risk"
    if probability >= threshold * medium_fraction:
        return "Medium Risk"
    return "Low Risk"


def decision_for(risk: str) -> str:
    return {"High Risk": "Flag for Review",
            "Medium Risk": "Monitor (below flag threshold)",
            "Low Risk": "No action"}[risk]


class PredictionEngine:
    def __init__(self, pipeline, metadata: dict):
        self.pipeline = pipeline
        self.metadata = metadata
        self.threshold = float(metadata["threshold"])
        self.model_name = metadata.get("display_name", metadata.get("model_name", "model"))
        self.medium_fraction = float(metadata.get("risk_medium_fraction", config.RISK_MEDIUM_FRACTION))
        if list(metadata.get("feature_columns", [])) != config.FEATURE_COLUMNS:
            raise ModelNotAvailableError(
                "Model was trained with a different feature set than this code expects. Retrain it.")

    @classmethod
    def load(cls, model_path: Path | str | None = None,
             metadata_path: Path | str | None = None) -> "PredictionEngine":
        mp = Path(model_path) if model_path else config.model_path()
        dp = Path(metadata_path) if metadata_path else config.metadata_path()
        if not mp.exists() or not dp.exists():
            raise ModelNotAvailableError(
                f"No trained model found at {mp}. Train one first: python run.py train")
        try:
            pipeline = joblib.load(mp)
            metadata = load_json(dp)
        except Exception as exc:  # corrupt file, version mismatch, ...
            raise ModelNotAvailableError(f"Could not load the model: {exc}") from exc
        return cls(pipeline, metadata)

    # ------------------------------------------------------------------
    def predict_frame(self, df: pd.DataFrame, explain: bool = False, top_k: int = 6) -> list[dict]:
        """Score every row. The input frame is never modified."""
        X = validate_feature_frame(df)
        proba = self.pipeline.predict_proba(X)[:, 1]
        explanations = explainability.explain_rows(self.pipeline, X, top_k) if explain else None
        results = []
        for i, p in enumerate(proba):
            p = float(p)
            risk = risk_category(p, self.threshold, self.medium_fraction)
            flagged = p >= self.threshold
            results.append({
                "reference_id": "CG-" + uuid.uuid4().hex[:12].upper(),
                "prediction": int(flagged),
                "status": "Potentially Fraudulent" if flagged else "Likely Legitimate",
                "fraud_probability": p,
                "risk_category": risk,
                "decision": decision_for(risk),
                "threshold": self.threshold,
                "model_name": self.model_name,
                "explanation": explanations[i] if explanations else None,
                "disclaimer": config.DISCLAIMER,
            })
        return results

    def predict_one(self, record: dict, explain: bool = True) -> dict:
        if not isinstance(record, dict):
            raise InputValidationError(["A transaction must be a mapping of feature name to value."])
        return self.predict_frame(pd.DataFrame([record]), explain=explain)[0]
