"""
Tests para src/collector.py — TweetCollector
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.collector import TASS_LABEL_MAP, TweetCollector

VALID_LABELS = {"POS", "NEG", "NEU"}


@pytest.fixture
def collector() -> TweetCollector:
    return TweetCollector()


# ── fetch_from_csv ─────────────────────────────────────────────────────────────

class TestFetchFromCsv:
    def test_returns_dataframe(self, collector, sample_csv):
        df = collector.fetch_from_csv(sample_csv)
        assert isinstance(df, pd.DataFrame)

    def test_has_text_column(self, collector, sample_csv):
        df = collector.fetch_from_csv(sample_csv)
        assert "text" in df.columns

    def test_row_count(self, collector, sample_csv):
        df = collector.fetch_from_csv(sample_csv)
        assert len(df) == 3

    def test_label_column_mapped(self, collector, sample_csv):
        """Etiquetas CSV deben ser POS/NEG/NEU (ya lo están en el fixture)."""
        df = collector.fetch_from_csv(sample_csv)
        assert "label" in df.columns
        assert set(df["label"].dropna().unique()).issubset(VALID_LABELS)

    def test_no_label_column_accepted(self, collector, sample_csv_no_label):
        """CSV sin columna 'label' es válido — solo 'text' es obligatorio."""
        df = collector.fetch_from_csv(sample_csv_no_label)
        assert "text" in df.columns
        assert "label" not in df.columns

    def test_missing_text_column_raises(self, collector, sample_csv_missing_col):
        with pytest.raises(ValueError, match="columna 'text'"):
            collector.fetch_from_csv(sample_csv_missing_col)

    def test_file_not_found_raises(self, collector, tmp_path):
        with pytest.raises(FileNotFoundError):
            collector.fetch_from_csv(tmp_path / "inexistente.csv")

    def test_tass_labels_normalized(self, collector, tmp_path):
        """Etiquetas tipo TASS ('P', 'N', 'NEU', 'P+', etc.) se convierten."""
        csv = tmp_path / "tass.csv"
        csv.write_text(
            "text,label\nhola,P\nfeo,N\nnormal,NEU\nbacano,P+\nmamera,N+\n",
            encoding="utf-8",
        )
        df = collector.fetch_from_csv(csv)
        assert set(df["label"].unique()).issubset(VALID_LABELS)


# ── fetch_mock_data ────────────────────────────────────────────────────────────

class TestFetchMockData:
    def test_returns_dataframe(self, collector):
        df = collector.fetch_mock_data()
        assert isinstance(df, pd.DataFrame)

    def test_expected_columns(self, collector):
        df = collector.fetch_mock_data()
        assert {"text", "label"}.issubset(df.columns)

    def test_row_count(self, collector):
        """El dataset mock tiene exactamente 50 tweets."""
        df = collector.fetch_mock_data()
        assert len(df) == 50

    def test_label_values_valid(self, collector):
        df = collector.fetch_mock_data()
        assert set(df["label"].unique()).issubset(VALID_LABELS)

    def test_all_three_labels_present(self, collector):
        df = collector.fetch_mock_data()
        assert set(df["label"].unique()) == VALID_LABELS

    def test_text_column_non_empty(self, collector):
        df = collector.fetch_mock_data()
        assert df["text"].notna().all()
        assert (df["text"].str.len() > 0).all()


# ── TASS_LABEL_MAP ─────────────────────────────────────────────────────────────

class TestTassLabelMap:
    @pytest.mark.parametrize("src, expected", [
        ("P",    "POS"),
        ("P+",   "POS"),
        ("N",    "NEG"),
        ("N+",   "NEG"),
        ("NEU",  "NEU"),
        ("NONE", "NEU"),
    ])
    def test_mapping(self, src, expected):
        assert TASS_LABEL_MAP[src] == expected
