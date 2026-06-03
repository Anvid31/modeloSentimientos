"""
Tests para src/models/sentiment_classifier.py — SentimentClassifier

El modelo real (robertuito via pysentimiento) se reemplaza por un mock
para que los tests sean rápidos y no requieran red ni GPU.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.models.sentiment_classifier import SentimentClassifier, LABELS

# ── Helpers ────────────────────────────────────────────────────────────────────

VALID_LABELS = set(LABELS)  # {"POS", "NEG", "NEU"}


def _make_analyzer_result(label: str = "POS", probas: dict | None = None) -> MagicMock:
    """Simula el objeto resultado que devuelve pysentimiento."""
    result = MagicMock()
    result.output = label
    result.probas = probas or {"POS": 0.97, "NEG": 0.01, "NEU": 0.02}
    return result


def _make_analyzer(label: str = "POS", probas: dict | None = None) -> MagicMock:
    """Simula el analyzer de pysentimiento."""
    analyzer = MagicMock()
    analyzer.predict.return_value = _make_analyzer_result(label, probas)
    return analyzer


# ── Fixture ────────────────────────────────────────────────────────────────────

@pytest.fixture
def clf_pos() -> SentimentClassifier:
    """Clasificador que siempre predice POS con confianza 0.97."""
    return SentimentClassifier(_make_analyzer("POS", {"POS": 0.97, "NEG": 0.01, "NEU": 0.02}))


@pytest.fixture
def clf_neg() -> SentimentClassifier:
    """Clasificador que siempre predice NEG."""
    return SentimentClassifier(_make_analyzer("NEG", {"POS": 0.03, "NEG": 0.95, "NEU": 0.02}))


@pytest.fixture
def clf_neu() -> SentimentClassifier:
    """Clasificador que siempre predice NEU."""
    return SentimentClassifier(_make_analyzer("NEU", {"POS": 0.10, "NEG": 0.10, "NEU": 0.80}))


# ── SentimentClassifier.load ───────────────────────────────────────────────────

class TestLoad:
    def test_returns_instance(self):
        mock_analyzer = _make_analyzer()
        with patch("pysentimiento.create_analyzer", return_value=mock_analyzer):
            clf = SentimentClassifier.load()
        assert isinstance(clf, SentimentClassifier)

    def test_calls_create_analyzer(self):
        mock_analyzer = _make_analyzer()
        with patch("pysentimiento.create_analyzer", return_value=mock_analyzer) as mock_fn:
            SentimentClassifier.load()
        mock_fn.assert_called_once()

    def test_custom_model_name_accepted(self):
        """load() acepta cualquier nombre de modelo sin lanzar error."""
        mock_analyzer = _make_analyzer()
        with patch("pysentimiento.create_analyzer", return_value=mock_analyzer):
            clf = SentimentClassifier.load(model_name="otro/modelo")
        assert isinstance(clf, SentimentClassifier)


# ── SentimentClassifier.predict ────────────────────────────────────────────────

class TestPredict:
    def test_returns_dict(self, clf_pos):
        result = clf_pos.predict("Qué chimba de día")
        assert isinstance(result, dict)

    def test_has_label_key(self, clf_pos):
        result = clf_pos.predict("texto")
        assert "label" in result

    def test_has_score_key(self, clf_pos):
        result = clf_pos.predict("texto")
        assert "score" in result

    def test_has_probabilities_key(self, clf_pos):
        result = clf_pos.predict("texto")
        assert "probabilities" in result

    def test_label_is_valid(self, clf_pos):
        result = clf_pos.predict("texto positivo")
        assert result["label"] in VALID_LABELS

    def test_score_in_range(self, clf_pos):
        result = clf_pos.predict("texto")
        assert 0.0 <= result["score"] <= 1.0

    def test_probabilities_have_all_labels(self, clf_pos):
        result = clf_pos.predict("texto")
        assert set(result["probabilities"].keys()) == VALID_LABELS

    def test_probabilities_are_floats(self, clf_pos):
        result = clf_pos.predict("texto")
        for v in result["probabilities"].values():
            assert isinstance(v, float)

    def test_score_equals_max_probability(self, clf_pos):
        result = clf_pos.predict("texto")
        assert result["score"] == max(result["probabilities"].values())

    def test_predict_neg(self, clf_neg):
        result = clf_neg.predict("qué mamera")
        assert result["label"] == "NEG"

    def test_predict_neu(self, clf_neu):
        result = clf_neu.predict("hoy es martes")
        assert result["label"] == "NEU"

    def test_empty_string_uses_fallback(self, clf_pos):
        """Texto vacío no debe lanzar excepción — se usa '.' como fallback."""
        result = clf_pos.predict("")
        assert result["label"] in VALID_LABELS

    def test_whitespace_only_uses_fallback(self, clf_pos):
        result = clf_pos.predict("   ")
        assert result["label"] in VALID_LABELS

    def test_probabilities_rounded_to_4_decimals(self, clf_pos):
        result = clf_pos.predict("texto")
        for v in result["probabilities"].values():
            assert v == round(v, 4)


# ── SentimentClassifier.predict_batch ─────────────────────────────────────────

class TestPredictBatch:
    def test_returns_list(self, clf_pos):
        results = clf_pos.predict_batch(["hola", "mundo"])
        assert isinstance(results, list)

    def test_length_matches_input(self, clf_pos):
        texts = ["uno", "dos", "tres"]
        results = clf_pos.predict_batch(texts)
        assert len(results) == len(texts)

    def test_each_item_is_dict(self, clf_pos):
        results = clf_pos.predict_batch(["hola", "adiós"])
        for item in results:
            assert isinstance(item, dict)

    def test_each_item_has_label(self, clf_pos):
        results = clf_pos.predict_batch(["uno", "dos"])
        for item in results:
            assert "label" in item
            assert item["label"] in VALID_LABELS

    def test_single_item_batch(self, clf_pos):
        results = clf_pos.predict_batch(["solo uno"])
        assert len(results) == 1

    def test_empty_batch_returns_empty_list(self, clf_pos):
        results = clf_pos.predict_batch([])
        assert results == []

    def test_large_batch(self, clf_pos):
        texts = ["tweet"] * 64
        results = clf_pos.predict_batch(texts)
        assert len(results) == 64
