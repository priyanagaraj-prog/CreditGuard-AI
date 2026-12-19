import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src import config


@pytest.fixture()
def client(trained_env):
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def rows(trained_env):
    df = pd.read_csv(config.artifact_path("sample_transactions.csv"))
    return df[config.FEATURE_COLUMNS].to_dict("records")


def test_root_and_health(client):
    assert client.get("/").json()["status"] == "running"
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_loaded"] is True


def test_model_info(client):
    body = client.get("/model-info").json()
    assert body["threshold"] > 0 and len(body["feature_columns"]) == 30


def test_predict_valid(client, rows):
    r = client.post("/predict", json=rows[0])
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["fraud_probability"] <= 1 and body["risk_category"] in {"Low Risk", "Medium Risk", "High Risk"}
    assert body["explanation"]["top_features"]


def test_predict_without_explanation(client, rows):
    body = client.post("/predict", params={"explain": False, "save_history": False}, json=rows[0]).json()
    assert body["explanation"] is None


@pytest.mark.parametrize("patch", [{"Amount": -1}, {"Time": -1}, {"V1": 1e9}])
def test_predict_rejects_out_of_range(client, rows, patch):
    assert client.post("/predict", json=rows[0] | patch).status_code == 422


def test_predict_rejects_missing_and_extra_fields(client, rows):
    missing = {k: v for k, v in rows[0].items() if k != "V5"}
    assert client.post("/predict", json=missing).status_code == 422
    assert client.post("/predict", json=rows[0] | {"card_number": "4111111111111111"}).status_code == 422


def test_predict_rejects_non_numeric(client, rows):
    assert client.post("/predict", json=rows[0] | {"V2": "abc"}).status_code == 422


def test_batch(client, rows):
    r = client.post("/predict/batch", json={"transactions": rows})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == len(rows) == len(body["results"])
    assert body["summary"]["flagged"] == sum(x["prediction"] for x in body["results"])


def test_batch_validation(client, rows):
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422
    assert client.post("/predict/batch", json={"transactions": [rows[0] | {"Amount": -3}]}).status_code == 422


def test_metrics_endpoint_returns_real_stored_results(client):
    body = client.get("/metrics").json()
    assert body["final"]["test"]["auprc"] is not None
    assert set(body["models"]) == set(config.MODEL_NAMES)


def test_history_roundtrip(client, rows):
    client.delete("/history")
    client.post("/predict", json=rows[0])
    client.post("/predict", json=rows[1], params={"save_history": False})
    h = client.get("/history").json()
    assert h["count"] == 1 and h["items"][0]["source"] == "api"
    assert client.delete("/history").json()["deleted"] == 1
    assert client.get("/history").json()["count"] == 0


def test_api_without_model_returns_503_not_crash(tmp_path, monkeypatch, rows):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "none")
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "none")
    with TestClient(app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.post("/predict", json=rows[0]).status_code == 503
        assert c.get("/model-info").status_code == 503
        assert c.get("/metrics").status_code == 404
