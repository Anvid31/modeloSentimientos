"""
Tests para src/preprocessor.py — TweetPreprocessor
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.preprocessor import TweetPreprocessor


@pytest.fixture
def prep() -> TweetPreprocessor:
    """Preprocesador con ajustes por defecto (keep_emojis=True)."""
    return TweetPreprocessor()


@pytest.fixture
def prep_no_emoji() -> TweetPreprocessor:
    return TweetPreprocessor(keep_emojis=False)


@pytest.fixture
def prep_lowercase() -> TweetPreprocessor:
    return TweetPreprocessor(lowercase=True)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "text": [
            "RT @usuario Hola a todos https://t.co/abc",
            "Me encanta el café ☕",
            "Qué mamera esto...",
        ]
    })


# ── clean: RT ─────────────────────────────────────────────────────────────────

class TestCleanRt:
    def test_removes_rt_prefix(self, prep):
        result = prep.clean("RT @usuario este tweet es genial")
        assert not result.startswith("RT")

    def test_removes_rt_case_insensitive(self, prep):
        result = prep.clean("rt @usuario mensaje")
        assert not result.lower().startswith("rt")

    def test_content_after_rt_preserved(self, prep):
        result = prep.clean("RT @usuario el contenido importa")
        assert "contenido" in result


# ── clean: URLs ───────────────────────────────────────────────────────────────

class TestCleanUrls:
    def test_removes_http_url(self, prep):
        result = prep.clean("checa esto http://ejemplo.com ahora")
        assert "http" not in result

    def test_removes_https_url(self, prep):
        result = prep.clean("https://t.co/xYz123 mira aquí")
        assert "https" not in result

    def test_removes_www_url(self, prep):
        result = prep.clean("visita www.ejemplo.com hoy")
        assert "www" not in result

    def test_text_outside_url_preserved(self, prep):
        result = prep.clean("texto antes https://t.co/xxx texto después")
        assert "texto antes" in result
        assert "texto después" in result


# ── clean: Menciones ──────────────────────────────────────────────────────────

class TestCleanMentions:
    def test_removes_mention(self, prep):
        result = prep.clean("hola @pepito qué tal")
        assert "@pepito" not in result

    def test_removes_multiple_mentions(self, prep):
        result = prep.clean("@user1 @user2 gracias a todos")
        assert "@" not in result

    def test_surrounding_text_preserved(self, prep):
        result = prep.clean("gracias @amigo por el apoyo")
        assert "gracias" in result
        assert "apoyo" in result


# ── clean: Hashtags ───────────────────────────────────────────────────────────

class TestCleanHashtags:
    def test_keeps_hashtag_text_by_default(self, prep):
        result = prep.clean("#Colombia es hermosa")
        assert "#" not in result
        assert "Colombia" in result

    def test_removes_full_hashtag_when_disabled(self):
        p = TweetPreprocessor(keep_hashtag_text=False)
        result = p.clean("#Colombia es hermosa")
        assert "Colombia" not in result
        assert "#" not in result


# ── clean: Emojis ─────────────────────────────────────────────────────────────

class TestCleanEmojis:
    def test_keeps_emojis_by_default(self, prep):
        result = prep.clean("me alegra mucho 😊")
        assert "😊" in result

    def test_removes_emojis_when_disabled(self, prep_no_emoji):
        result = prep_no_emoji.clean("me alegra mucho 😊 🔥")
        assert "😊" not in result
        assert "🔥" not in result

    def test_text_preserved_after_emoji_removal(self, prep_no_emoji):
        result = prep_no_emoji.clean("excelente 🎉 resultado")
        assert "excelente" in result
        assert "resultado" in result


# ── clean: Letras repetidas ───────────────────────────────────────────────────

class TestCleanRepeatedChars:
    def test_reduces_long_repetition(self, prep):
        result = prep.clean("hooooooola")
        assert len(result) < len("hooooooola")

    def test_short_repetition_kept(self, prep):
        # "aa" (2 repeticiones) no debe alterarse
        assert prep.clean("aa") == "aa"


# ── clean: Casos edge ─────────────────────────────────────────────────────────

class TestCleanEdgeCases:
    def test_none_returns_empty(self, prep):
        assert prep.clean(None) == ""  # type: ignore[arg-type]

    def test_integer_returns_empty(self, prep):
        assert prep.clean(42) == ""  # type: ignore[arg-type]

    def test_empty_string_returns_empty(self, prep):
        assert prep.clean("") == ""

    def test_whitespace_only_returns_empty(self, prep):
        assert prep.clean("   ") == ""

    def test_lowercase_option(self, prep_lowercase):
        result = prep_lowercase.clean("Hola MUNDO")
        assert result == result.lower()


# ── normalize ─────────────────────────────────────────────────────────────────

class TestNormalize:
    def test_normalize_is_alias_of_clean(self, prep):
        text = "RT @user hola https://t.co/x"
        assert prep.normalize(text) == prep.clean(text)


# ── process_batch ─────────────────────────────────────────────────────────────

class TestProcessBatch:
    def test_adds_output_column(self, prep, sample_df):
        result = prep.process_batch(sample_df)
        assert "text_clean" in result.columns

    def test_original_column_unchanged(self, prep, sample_df):
        original_texts = sample_df["text"].tolist()
        prep.process_batch(sample_df)  # no inplace
        assert sample_df["text"].tolist() == original_texts

    def test_inplace_overwrites_column(self, prep, sample_df):
        result = prep.process_batch(sample_df.copy(), output_col="text", inplace=True)
        # Debe devolver el mismo df (o uno con la columna 'text' modificada)
        assert "text" in result.columns

    def test_urls_removed_in_batch(self, prep, sample_df):
        result = prep.process_batch(sample_df)
        for cleaned in result["text_clean"]:
            assert "https" not in cleaned
            assert "http" not in cleaned

    def test_row_count_preserved(self, prep, sample_df):
        result = prep.process_batch(sample_df)
        assert len(result) == len(sample_df)

    def test_custom_text_column(self, prep):
        df = pd.DataFrame({"tweet": ["hola @user", "chao https://t.co/x"]})
        result = prep.process_batch(df, text_col="tweet")
        assert "text_clean" in result.columns
        assert len(result) == 2
