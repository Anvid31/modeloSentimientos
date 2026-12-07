"""
SentimentClassifier — wrapper de inferencia sobre robertuito via pysentimiento.

Etiquetas de salida: POS / NEG / NEU  (score de confianza 0-1)

Uso::

    clf = SentimentClassifier.load()
    clf.predict("¡Qué chimba de día!")
    # {"label": "POS", "score": 0.97, "probabilities": {"POS": 0.97, "NEG": 0.01, "NEU": 0.02}}

    clf.predict_batch(["Buenísimo", "Qué mamera", "Es un día cualquiera"])
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Clases válidas del modelo
LABELS = ("POS", "NEG", "NEU")


class SentimentClassifier:
    """
    Envuelve el analyzer de pysentimiento para exponer una interfaz
    consistente con el resto del proyecto (predict / predict_batch).

    El modelo se carga una sola vez al instanciar (o al llamar load()).
    """

    def __init__(self, analyzer) -> None:
        self._analyzer = analyzer

    # ── Constructor ───────────────────────────────────────────────────────────

    @classmethod
    def load(cls, model_name: str = "pysentimiento/robertuito-sentiment-analysis") -> "SentimentClassifier":
        """
        Carga el analyzer de pysentimiento.

        Args:
            model_name: Nombre del modelo en HuggingFace Hub.
                        Por defecto usa robertuito-sentiment-analysis.

        Returns:
            Instancia lista para inferencia.
        """
        from pysentimiento import create_analyzer  # import lazy

        logger.info("Cargando modelo de sentimiento: %s", model_name)
        analyzer = create_analyzer(task="sentiment", lang="es")
        logger.info("Modelo listo.")
        return cls(analyzer)

    # ── Inferencia ────────────────────────────────────────────────────────────

    def predict(self, text: str) -> dict:
        """
        Clasifica un texto.

        Args:
            text: Texto a clasificar (tweet o fragmento en español).

        Returns:
            Diccionario con::

                {
                    "label": "POS" | "NEG" | "NEU",
                    "score": float,          # confianza de la clase predicha
                    "probabilities": {
                        "POS": float,
                        "NEG": float,
                        "NEU": float,
                    }
                }
        """
        safe_text = text.strip() if isinstance(text, str) and text.strip() else "."
        result = self._analyzer.predict(safe_text)
        probas = {k: round(float(v), 4) for k, v in result.probas.items()}
        return {
            "label": result.output,
            "score": round(max(probas.values()), 4),
            "probabilities": probas,
        }

    def predict_batch(self, texts: list[str]) -> list[dict]:
        """
        Clasifica una lista de textos.

        Args:
            texts: Lista de textos en español.

        Returns:
            Lista de dicts con el mismo formato que :meth:`predict`.
        """
        return [self.predict(t) for t in texts]
