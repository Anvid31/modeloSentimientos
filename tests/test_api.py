"""
Tests para api/main.py — endpoints FastAPI

El SentimentClassifier se reemplaza por un mock para que los tests
no descarguen ni carguen el modelo real (rápido y sin red).
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import app

# ── Resultado mock ─────────────────────────────────────────────────────────────
MOCK_RESULT = {
    "label": "POS",
    "score": 0.97,
    "probabilities": {"POS": 0.97, "NEG": 0.01, "NEU": 0.02},
}


def _make_mock_clf() -> MagicMock:
    clf = MagicMock()
    clf.predict.return_value = MOCK_RESULT
    clf.predict_batch.return_value = [MOCK_RESULT, MOCK_RESULT]
    return clf


@pytest.fixture(scope="module")
def client():
    """
    TestClient con SentimentClassifier.load() parcheado.
    El context manager activa el lifespan de FastAPI.
    El mock de predict_batch es dinámico: devuelve tantos resultados como textos.
    """
    mock_clf = _make_mock_clf()
    mock_clf.predict_batch.side_effect = lambda texts: [MOCK_RESULT] * len(texts)
    with patch("api.main.SentimentClassifier.load", return_value=mock_clf):
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


# ── /health ───────────────────────────────────────────────────────────────────

class TestHealth:
    def test_status_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_status_ok(self, client):
        data = resp = client.get("/health").json()
        assert data["status"] == "ok"

    def test_response_has_model(self, client):
        data = client.get("/health").json()
        assert "model" in data
        assert data["model"]  # no vacío

    def test_response_has_device(self, client):
        data = client.get("/health").json()
        assert "device" in data


# ── POST /predict ─────────────────────────────────────────────────────────────

class TestPredict:
    def test_valid_text_200(self, client):
        resp = client.post("/predict", json={"text": "Qué chimba de día"})
        assert resp.status_code == 200

    def test_response_schema(self, client):
        data = client.post("/predict", json={"text": "buenísimo"}).json()
        assert "label" in data
        assert "score" in data
        assert "probabilities" in data

    def test_label_is_valid(self, client):
        data = client.post("/predict", json={"text": "buenísimo"}).json()
        assert data["label"] in {"POS", "NEG", "NEU"}

    def test_score_range(self, client):
        data = client.post("/predict", json={"text": "buenísimo"}).json()
        assert 0.0 <= data["score"] <= 1.0

    def test_probabilities_sum_to_one(self, client):
        data = client.post("/predict", json={"text": "buenísimo"}).json()
        prob_sum = sum(data["probabilities"].values())
        assert abs(prob_sum - 1.0) < 0.05  # tolerancia por redondeo

    def test_empty_text_422(self, client):
        """min_length=1 en el schema → 422 Unprocessable Entity."""
        resp = client.post("/predict", json={"text": ""})
        assert resp.status_code == 422

    def test_missing_text_field_422(self, client):
        resp = client.post("/predict", json={})
        assert resp.status_code == 422

    def test_text_too_long_422(self, client):
        """max_length=512 en el schema."""
        resp = client.post("/predict", json={"text": "a" * 513})
        assert resp.status_code == 422

    def test_non_json_body_422(self, client):
        resp = client.post("/predict", content=b"texto plano", headers={"content-type": "text/plain"})
        assert resp.status_code in {415, 422}


# ── POST /predict/batch ───────────────────────────────────────────────────────

class TestPredictBatch:
    def test_valid_batch_200(self, client):
        resp = client.post("/predict/batch", json={"texts": ["hola", "chao"]})
        assert resp.status_code == 200

    def test_response_has_results_key(self, client):
        data = client.post("/predict/batch", json={"texts": ["hola"]}).json()
        assert "results" in data

    def test_result_count_matches_input(self, client):
        """El mock devuelve tantos resultados como textos enviados."""
        data = client.post("/predict/batch", json={"texts": ["a", "b", "c"]}).json()
        assert len(data["results"]) == 3

    def test_empty_list_422(self, client):
        """min_length=1 en BatchPredictRequest."""
        resp = client.post("/predict/batch", json={"texts": []})
        assert resp.status_code == 422

    def test_batch_too_large_422(self, client):
        """max_length=64 en BatchPredictRequest."""
        texts = ["tweet"] * 65
        resp = client.post("/predict/batch", json={"texts": texts})
        assert resp.status_code == 422

    def test_single_item_batch(self, client):
        data = client.post("/predict/batch", json={"texts": ["uno solo"]}).json()
        assert isinstance(data["results"], list)
        assert len(data["results"]) >= 1

    def test_each_result_has_label(self, client):
        data = client.post("/predict/batch", json={"texts": ["hola", "adiós"]}).json()
        for result in data["results"]:
            assert "label" in result
            assert result["label"] in {"POS", "NEG", "NEU"}


# ── Rutas desconocidas ────────────────────────────────────────────────────────

class TestUnknownRoutes:
    def test_unknown_get_404(self, client):
        resp = client.get("/ruta/desconocida")
        assert resp.status_code == 404

    def test_unknown_post_404(self, client):
        resp = client.post("/predict/inexistente", json={})
        assert resp.status_code == 404
