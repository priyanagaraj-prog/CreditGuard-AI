"""CreditGuard AI - FastAPI backend.

Run:  uvicorn api.main:app --reload     (docs at /docs)
The model is loaded lazily, so the API starts even before training and
reports ``model_loaded: false`` until a model exists.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model

from database import history as history_db
from src import config
from src.predict import ModelNotAvailableError, PredictionEngine
from src.preprocessing import InputValidationError
from src.utils import load_json

logger = logging.getLogger("creditguard.api")

# --------------------------------------------------------------- schemas
_field_defs = {}
for _col in config.FEATURE_COLUMNS:
    if _col == config.TIME_COLUMN:
        _field_defs[_col] = (float, Field(..., ge=0, allow_inf_nan=False,
                                          description="Seconds since the first transaction in the dataset."))
    elif _col == config.AMOUNT_COLUMN:
        _field_defs[_col] = (float, Field(..., ge=0, le=config.MAX_AMOUNT, allow_inf_nan=False,
                                          description="Transaction amount (non-negative)."))
    else:
        _field_defs[_col] = (float, Field(..., ge=-config.MAX_ABS_PCA_VALUE, le=config.MAX_ABS_PCA_VALUE,
                                          allow_inf_nan=False,
                                          description="Anonymised PCA component (no real-world meaning)."))

# Illustrative, synthetic example (all-zero PCA components) - not a real transaction.
_EXAMPLE = {c: 0.0 for c in config.FEATURE_COLUMNS}
_EXAMPLE["Amount"] = 25.0

TransactionInput = create_model(
    "TransactionInput",
    __config__=ConfigDict(extra="forbid", json_schema_extra={"example": _EXAMPLE}),
    **_field_defs,
)


class PredictionResult(BaseModel):
    reference_id: str
    prediction: int
    status: str
    fraud_probability: float
    risk_category: str
    decision: str
    threshold: float
    model_name: str
    explanation: dict | None = None
    disclaimer: str


class BatchRequest(BaseModel):
    transactions: list[TransactionInput] = Field(..., min_length=1, max_length=config.MAX_BATCH_SIZE)


# ------------------------------------------------------------------ app
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = None
    try:
        app.state.engine = PredictionEngine.load()
        logger.info("Model loaded: %s", app.state.engine.model_name)
    except ModelNotAvailableError as exc:
        logger.warning("Starting without a model: %s", exc)
    yield


app = FastAPI(
    title="CreditGuard AI API",
    version=config.API_VERSION,
    description="Credit card fraud detection on the public, anonymised Kaggle dataset. "
                "Educational prototype - never send real card numbers, CVVs, PINs or passwords.",
    lifespan=lifespan,
)


def get_engine(request: Request) -> PredictionEngine:
    """Return the loaded engine, retrying the load if a model appeared since startup."""
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        engine = PredictionEngine.load()  # raises ModelNotAvailableError
        request.app.state.engine = engine
    return engine


@app.exception_handler(InputValidationError)
async def _invalid_input(_: Request, exc: InputValidationError):
    return JSONResponse(status_code=422, content={"detail": "Invalid transaction input",
                                                  "problems": exc.problems})


@app.exception_handler(ModelNotAvailableError)
async def _no_model(_: Request, exc: ModelNotAvailableError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def _unexpected(_: Request, exc: Exception):
    logger.exception("Unhandled error")
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# ------------------------------------------------------------ endpoints
@app.get("/", tags=["info"])
def root():
    return {"name": "CreditGuard AI API", "version": config.API_VERSION, "status": "running",
            "docs": "/docs", "disclaimer": config.DISCLAIMER}


@app.get("/health", tags=["info"])
def health(request: Request):
    engine = getattr(request.app.state, "engine", None)
    if engine is None and config.model_path().exists():
        try:
            engine = request.app.state.engine = PredictionEngine.load()
        except ModelNotAvailableError:
            engine = None
    return {"status": "ok", "model_loaded": engine is not None,
            "model_name": engine.model_name if engine else None,
            "hint": None if engine else "Train a model first: python run.py train"}


@app.get("/model-info", tags=["model"])
def model_info(request: Request):
    engine = get_engine(request)
    meta = {k: v for k, v in engine.metadata.items() if k != "feature_columns"}
    meta["n_features"] = len(engine.metadata["feature_columns"])
    meta["feature_columns"] = engine.metadata["feature_columns"]
    return meta


@app.post("/predict", response_model=PredictionResult, tags=["prediction"])
def predict(transaction: TransactionInput, request: Request,
            explain: bool = Query(True, description="Include top feature contributions."),
            save_history: bool = Query(True, description="Store the (feature-free) result in history.")):
    engine = get_engine(request)
    result = engine.predict_one(transaction.model_dump(), explain=explain)
    if save_history:
        history_db.add_predictions([result], source="api")
    return result


@app.post("/predict/batch", tags=["prediction"])
def predict_batch(payload: BatchRequest, request: Request,
                  save_history: bool = Query(False)):
    import pandas as pd
    engine = get_engine(request)
    frame = pd.DataFrame([t.model_dump() for t in payload.transactions])
    results = engine.predict_frame(frame, explain=False)
    if save_history:
        history_db.add_predictions(results, source="api-batch")
    flagged = sum(r["prediction"] for r in results)
    by_risk: dict[str, int] = {}
    for r in results:
        by_risk[r["risk_category"]] = by_risk.get(r["risk_category"], 0) + 1
    return {"count": len(results), "results": results,
            "summary": {"flagged": flagged, "flagged_percentage": 100 * flagged / len(results),
                        "by_risk_category": by_risk}}


@app.get("/metrics", tags=["model"])
def metrics():
    data = load_json(config.artifact_path("metrics.json"))
    if data is None:
        raise HTTPException(status_code=404, detail="No evaluation metrics found. Run: python run.py train")
    return data


@app.get("/history", tags=["history"])
def history(limit: int = Query(50, ge=1, le=1000)):
    return {"count": history_db.count(), "items": history_db.list_history(limit)}


@app.delete("/history", tags=["history"])
def clear_history():
    return {"deleted": history_db.clear_history()}
