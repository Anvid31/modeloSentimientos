"""
TweetPreprocessor — limpieza y normalización de tweets para robertuito.

robertuito fue entrenado con tweets reales (emojis incluidos), por lo que
la limpieza es conservadora: eliminar ruido técnico (URLs, menciones, RT)
pero preservar emojis y expresiones informales por defecto.

Uso básico::

    from src.preprocessor import TweetPreprocessor

    prep = TweetPreprocessor(keep_emojis=True)
    print(prep.clean("RT @user hoy estuvo chimba el evento 🔥 https://t.co/xxx"))
    # → "hoy estuvo chimba el evento 🔥"

    df_limpio = prep.process_batch(df)          # columna 'text_clean' añadida
    df_inplace = prep.process_batch(df,          # sobreescribe 'text'
                                    output_col="text",
                                    inplace=True)
"""
from __future__ import annotations

import re

import pandas as pd


class TweetPreprocessor:
    """
    Preprocesador liviano de tweets orientado a inferencia con robertuito.

    Parámetros configurables en el constructor:
        keep_emojis (bool):       Conservar emojis. **True** recomendado para
                                  robertuito, que fue entrenado con ellos.
        keep_hashtag_text (bool): Extraer el texto del hashtag (#Colombia →
                                  Colombia) en lugar de eliminar todo el token.
        lowercase (bool):         Convertir a minúsculas. **False** recomendado
                                  porque robertuito usa tokenización caseada.
    """

    # ── Patrones compilados ───────────────────────────────────────────────────
    _RE_URL     = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
    _RE_MENTION = re.compile(r"@\w{1,50}")
    _RE_RT      = re.compile(r"^\s*RT\s*:?\s*", re.IGNORECASE)
    _RE_HASHTAG = re.compile(r"#(\w+)")
    _RE_EMOJI   = re.compile(
        "[\U00010000-\U0010ffff"
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "\u2600-\u26FF\u2700-\u27BF]+",
        flags=re.UNICODE,
    )
    _RE_SPACES  = re.compile(r"\s+")
    _RE_REPEAT  = re.compile(r"(.)\1{3,}")  # "hooooola" → "hoola"

    def __init__(
        self,
        keep_emojis: bool = True,
        keep_hashtag_text: bool = True,
        lowercase: bool = False,
    ) -> None:
        self.keep_emojis = keep_emojis
        self.keep_hashtag_text = keep_hashtag_text
        self.lowercase = lowercase

    # ── API pública ───────────────────────────────────────────────────────────

    def clean(self, text: str) -> str:
        """
        Elimina ruido técnico del tweet.

        Pasos aplicados (en orden):
          1. Prefijo RT
          2. URLs
          3. Menciones @usuario
          4. Hashtags (conserva texto si keep_hashtag_text=True)
          5. Emojis (solo si keep_emojis=False)
          6. Letras repetidas excesivamente (4+) → 2 repeticiones
          7. Espacios múltiples

        Args:
            text: Tweet original (str). Si recibe None o no-str devuelve "".

        Returns:
            Tweet limpio como str.
        """
        if not isinstance(text, str):
            return ""

        text = self._RE_RT.sub("", text)
        text = self._RE_URL.sub("", text)
        text = self._RE_MENTION.sub("", text)

        if self.keep_hashtag_text:
            text = self._RE_HASHTAG.sub(r"\1", text)
        else:
            text = self._RE_HASHTAG.sub("", text)

        if not self.keep_emojis:
            text = self._RE_EMOJI.sub("", text)

        text = self._RE_REPEAT.sub(r"\1\1", text)
        text = self._RE_SPACES.sub(" ", text).strip()

        if self.lowercase:
            text = text.lower()

        return text

    def normalize(self, text: str) -> str:
        """
        Alias semántico de :meth:`clean`.

        Útil para llamadas en pipelines que esperan un método ``normalize``.
        """
        return self.clean(text)

    def process_batch(
        self,
        df: pd.DataFrame,
        text_col: str = "text",
        output_col: str = "text_clean",
        inplace: bool = False,
    ) -> pd.DataFrame:
        """
        Aplica :meth:`clean` a una columna de un DataFrame.

        Args:
            df:         DataFrame de entrada.
            text_col:   Columna con los tweets originales (debe existir).
            output_col: Columna de salida. Si es igual a text_col, sobreescribe
                        los valores originales.
            inplace:    Si True modifica df; si False (defecto) trabaja en copia.

        Returns:
            DataFrame con la columna ``output_col`` añadida o actualizada.

        Raises:
            ValueError: Si ``text_col`` no existe en el DataFrame.
        """
        if text_col not in df.columns:
            raise ValueError(
                f"Columna '{text_col}' no encontrada. "
                f"Columnas disponibles: {list(df.columns)}"
            )

        result = df if inplace else df.copy()
        result[output_col] = result[text_col].apply(self.clean)
        return result
