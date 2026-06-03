"""
Tests para src/evaluator.py — ModelEvaluator
"""
from __future__ import annotations

from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.evaluator import ModelEvaluator, LABELS


# ── Fixtures ───────────────────────────────────────────────────────────────────

def _make_classifier(predictions: list[dict]) -> MagicMock:
    """Mock de SentimentClassifier que devuelve *predictions* en predict_batch."""
    clf = MagicMock()
    clf.predict_batch.side_effect = lambda texts: predictions[: len(texts)]
    return clf


@pytest.fixture
def balanced_df() -> pd.DataFrame:
    """DataFrame con 3 ejemplos, uno por clase, todos predichos correctamente."""
    return pd.DataFrame({
        "text":  ["buen día", "qué mamera", "hoy es lunes"],
        "label": ["POS",      "NEG",         "NEU"],
    })


@pytest.fixture
def perfect_clf(balanced_df) -> MagicMock:
    """Clasificador que acierta todas las predicciones del balanced_df."""
    preds = [
        {"label": "POS", "score": 0.97, "probabilities": {"POS": 0.97, "NEG": 0.01, "NEU": 0.02}},
        {"label": "NEG", "score": 0.95, "probabilities": {"POS": 0.02, "NEG": 0.95, "NEU": 0.03}},
        {"label": "NEU", "score": 0.80, "probabilities": {"POS": 0.10, "NEG": 0.10, "NEU": 0.80}},
    ]
    return _make_classifier(preds)


@pytest.fixture
def wrong_clf(balanced_df) -> MagicMock:
    """Clasificador que se equivoca en todas las predicciones."""
    preds = [
        {"label": "NEG", "score": 0.60, "probabilities": {"POS": 0.20, "NEG": 0.60, "NEU": 0.20}},
        {"label": "NEU", "score": 0.55, "probabilities": {"POS": 0.25, "NEG": 0.20, "NEU": 0.55}},
        {"label": "POS", "score": 0.50, "probabilities": {"POS": 0.50, "NEG": 0.25, "NEU": 0.25}},
    ]
    return _make_classifier(preds)


@pytest.fixture
def evaluator_perfect(perfect_clf) -> ModelEvaluator:
    return ModelEvaluator(perfect_clf)


@pytest.fixture
def evaluator_wrong(wrong_clf) -> ModelEvaluator:
    return ModelEvaluator(wrong_clf)


# ── evaluate: estructura del reporte ──────────────────────────────────────────

class TestEvaluateStructure:
    def test_returns_dict(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert isinstance(report, dict)

    def test_has_summary_key(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert "summary" in report

    def test_has_per_class_key(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert "per_class" in report

    def test_has_confusion_matrix_key(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert "confusion_matrix" in report

    def test_has_predictions_key(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert "predictions" in report

    def test_labels_key_contains_all_classes(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert set(report["labels"]) == set(LABELS)


# ── evaluate: summary ──────────────────────────────────────────────────────────

class TestEvaluateSummary:
    def test_n_samples_correct(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert report["summary"]["n_samples"] == len(balanced_df)

    def test_perfect_accuracy(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert report["summary"]["accuracy"] == 1.0

    def test_perfect_f1_macro(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert report["summary"]["f1_macro"] == 1.0

    def test_wrong_accuracy_is_zero(self, evaluator_wrong, balanced_df):
        report = evaluator_wrong.evaluate(balanced_df)
        assert report["summary"]["accuracy"] == 0.0

    def test_elapsed_s_positive(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert report["summary"]["elapsed_s"] >= 0

    def test_tweets_per_s_positive(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert report["summary"]["tweets_per_s"] > 0


# ── evaluate: per_class ────────────────────────────────────────────────────────

class TestEvaluatePerClass:
    def test_per_class_has_all_labels(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert set(report["per_class"].keys()) == set(LABELS)

    def test_per_class_has_required_keys(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        for lbl in LABELS:
            metrics = report["per_class"][lbl]
            assert "precision" in metrics
            assert "recall"    in metrics
            assert "f1"        in metrics
            assert "support"   in metrics

    def test_perfect_f1_per_class(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        for lbl in LABELS:
            assert report["per_class"][lbl]["f1"] == 1.0

    def test_support_sums_to_n_samples(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        total = sum(report["per_class"][lbl]["support"] for lbl in LABELS)
        assert total == len(balanced_df)


# ── evaluate: confusion matrix ────────────────────────────────────────────────

class TestEvaluateConfusionMatrix:
    def test_is_list_of_lists(self, evaluator_perfect, balanced_df):
        cm = evaluator_perfect.evaluate(balanced_df)["confusion_matrix"]
        assert isinstance(cm, list)
        assert all(isinstance(row, list) for row in cm)

    def test_shape_3x3(self, evaluator_perfect, balanced_df):
        cm = evaluator_perfect.evaluate(balanced_df)["confusion_matrix"]
        assert len(cm) == 3
        assert all(len(row) == 3 for row in cm)

    def test_perfect_diagonal(self, evaluator_perfect, balanced_df):
        cm = evaluator_perfect.evaluate(balanced_df)["confusion_matrix"]
        for i in range(3):
            assert cm[i][i] == 1  # balanced: 1 muestra por clase


# ── evaluate: predictions DataFrame ──────────────────────────────────────────

class TestEvaluatePredictions:
    def test_returns_dataframe(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert isinstance(report["predictions"], pd.DataFrame)

    def test_has_pred_label_column(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert "pred_label" in report["predictions"].columns

    def test_has_pred_score_column(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert "pred_score" in report["predictions"].columns

    def test_has_correct_column(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert "correct" in report["predictions"].columns

    def test_all_correct_on_perfect_clf(self, evaluator_perfect, balanced_df):
        report = evaluator_perfect.evaluate(balanced_df)
        assert report["predictions"]["correct"].all()

    def test_none_correct_on_wrong_clf(self, evaluator_wrong, balanced_df):
        report = evaluator_wrong.evaluate(balanced_df)
        assert not report["predictions"]["correct"].any()


# ── evaluate: manejo de errores ───────────────────────────────────────────────

class TestEvaluateEdgeCases:
    def test_drops_invalid_labels(self, perfect_clf):
        """Filas con etiquetas no válidas se ignoran."""
        df = pd.DataFrame({
            "text":  ["bueno", "malo", "raro"],
            "label": ["POS",   "NEG",  "INVALID"],
        })
        evaluator = ModelEvaluator(perfect_clf)
        report = evaluator.evaluate(df)
        assert report["summary"]["n_samples"] == 2

    def test_empty_dataframe_raises(self, perfect_clf):
        df = pd.DataFrame({"text": [], "label": []})
        evaluator = ModelEvaluator(perfect_clf)
        with pytest.raises(ValueError):
            evaluator.evaluate(df)

    def test_all_invalid_labels_raises(self, perfect_clf):
        df = pd.DataFrame({"text": ["hola"], "label": ["INVALID"]})
        evaluator = ModelEvaluator(perfect_clf)
        with pytest.raises(ValueError):
            evaluator.evaluate(df)

    def test_custom_column_names(self, perfect_clf):
        df = pd.DataFrame({
            "tweet":     ["buen día", "qué mamera", "hoy es lunes"],
            "sentiment": ["POS",      "NEG",         "NEU"],
        })
        preds = [
            {"label": "POS", "score": 0.9, "probabilities": {}},
            {"label": "NEG", "score": 0.9, "probabilities": {}},
            {"label": "NEU", "score": 0.9, "probabilities": {}},
        ]
        clf = _make_classifier(preds)
        evaluator = ModelEvaluator(clf)
        report = evaluator.evaluate(df, text_col="tweet", label_col="sentiment")
        assert report["summary"]["n_samples"] == 3


# ── evaluate: con preprocessor ────────────────────────────────────────────────

class TestEvaluateWithPreprocessor:
    def test_preprocessor_is_called(self, perfect_clf, balanced_df):
        mock_prep = MagicMock()
        mock_prep.clean.side_effect = lambda t: t  # pasa el texto sin cambios
        evaluator = ModelEvaluator(perfect_clf, preprocessor=mock_prep)
        evaluator.evaluate(balanced_df)
        assert mock_prep.clean.call_count == len(balanced_df)


# ── save ──────────────────────────────────────────────────────────────────────

class TestSave:
    def test_creates_file(self, evaluator_perfect, balanced_df, tmp_path):
        report = evaluator_perfect.evaluate(balanced_df)
        out = tmp_path / "report.json"
        evaluator_perfect.save(report, path=out)
        assert out.exists()

    def test_file_is_valid_json(self, evaluator_perfect, balanced_df, tmp_path):
        import json
        report = evaluator_perfect.evaluate(balanced_df)
        out = tmp_path / "report.json"
        evaluator_perfect.save(report, path=out)
        data = json.loads(out.read_text(encoding="utf-8"))
        assert "summary" in data

    def test_does_not_include_predictions_df(self, evaluator_perfect, balanced_df, tmp_path):
        import json
        report = evaluator_perfect.evaluate(balanced_df)
        out = tmp_path / "report.json"
        evaluator_perfect.save(report, path=out)
        data = json.loads(out.read_text(encoding="utf-8"))
        assert "predictions" not in data

    def test_creates_parent_directory(self, evaluator_perfect, balanced_df, tmp_path):
        report = evaluator_perfect.evaluate(balanced_df)
        out = tmp_path / "nested" / "dir" / "report.json"
        evaluator_perfect.save(report, path=out)
        assert out.exists()

    def test_returns_path(self, evaluator_perfect, balanced_df, tmp_path):
        report = evaluator_perfect.evaluate(balanced_df)
        out = tmp_path / "report.json"
        result = evaluator_perfect.save(report, path=out)
        assert isinstance(result, Path)


# ── print_report ──────────────────────────────────────────────────────────────

class TestPrintReport:
    def test_runs_without_error(self, evaluator_perfect, balanced_df, capsys):
        report = evaluator_perfect.evaluate(balanced_df)
        ModelEvaluator.print_report(report)
        captured = capsys.readouterr()
        assert "F1 macro" in captured.out
        assert "Accuracy" in captured.out
