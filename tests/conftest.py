"""
Fixtures compartidas para todos los tests del proyecto.
"""
from __future__ import annotations

import textwrap
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest


# ── Resultado mock que devuelve el clasificador falso ─────────────────────────
MOCK_RESULT = {
    "label": "POS",
    "score": 0.97,
    "probabilities": {"POS": 0.97, "NEG": 0.01, "NEU": 0.02},
}


@pytest.fixture
def mock_classifier() -> MagicMock:
    """SentimentClassifier simulado que no carga ningún modelo real."""
    clf = MagicMock()
    clf.predict.return_value = MOCK_RESULT
    clf.predict_batch.side_effect = lambda texts: [MOCK_RESULT] * len(texts)
    return clf


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    """CSV con columna 'text' y etiquetas POS/NEG/NEU."""
    csv_path = tmp_path / "tweets.csv"
    csv_path.write_text(
        textwrap.dedent("""\
            text,label
            ¡Qué chimba de día!,POS
            Qué mamera todo esto,NEG
            Hoy es martes,NEU
        """),
        encoding="utf-8",
    )
    return csv_path


@pytest.fixture
def sample_csv_no_label(tmp_path: Path) -> Path:
    """CSV con solo columna 'text' (sin etiqueta)."""
    csv_path = tmp_path / "tweets_nolabel.csv"
    csv_path.write_text(
        textwrap.dedent("""\
            text
            Buenos días a todos
            No me gustó nada
        """),
        encoding="utf-8",
    )
    return csv_path


@pytest.fixture
def sample_csv_missing_col(tmp_path: Path) -> Path:
    """CSV sin columna 'text' — debe provocar ValueError."""
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text(
        "tweet,sentiment\nhola,POS\n",
        encoding="utf-8",
    )
    return csv_path
