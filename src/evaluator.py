"""
ModelEvaluator — métricas baseline para SentimentClassifier.

Calcula accuracy, F1 macro, precision/recall/F1 por clase y matriz de
confusión sobre cualquier DataFrame con columnas 'text' y 'label'.

Uso::

    from src.evaluator import ModelEvaluator
    from src.models import SentimentClassifier
    from src.collector import TweetCollector
    from src.preprocessor import TweetPreprocessor

    clf   = SentimentClassifier.load()
    df    = TweetCollector().fetch_mock_data()
    eval_ = ModelEvaluator(clf)
    report = eval_.evaluate(df)

    print(report["summary"])
    # {'accuracy': 0.72, 'f1_macro': 0.70, 'n_samples': 50, ...}

    # Guardar resultados
    eval_.save(report, path="data/processed/baseline.json")
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

LABELS = ["POS", "NEG", "NEU"]


class ModelEvaluator:
    """
    Evalúa un SentimentClassifier sobre un DataFrame etiquetado.

    Args:
        classifier: Instancia de SentimentClassifier lista para inferencia.
        preprocessor: TweetPreprocessor opcional. Si se pasa, limpia los textos
                      antes de la inferencia.
    """

    def __init__(self, classifier, preprocessor=None) -> None:
        self._clf  = classifier
        self._prep = preprocessor

    # ── Evaluación principal ──────────────────────────────────────────────────

    def evaluate(
        self,
        df: pd.DataFrame,
        text_col: str = "text",
        label_col: str = "label",
    ) -> dict:
        """
        Evalúa el modelo sobre *df* y devuelve un dict con métricas completas.

        Args:
            df:        DataFrame con al menos columnas *text_col* y *label_col*.
            text_col:  Columna de texto de entrada.
            label_col: Columna con etiquetas reales (POS / NEG / NEU).

        Returns:
            Diccionario con claves:

            - ``summary``      : métricas globales (accuracy, F1 macro, …)
            - ``per_class``    : precision / recall / F1 por clase
            - ``confusion_matrix``: lista de listas (filas=real, cols=pred)
            - ``predictions``  : DataFrame con texto, etiqueta real y predicha
        """
        from sklearn.metrics import (
            accuracy_score,
            confusion_matrix,
            precision_recall_fscore_support,
        )

        df_eval = (
            df[[text_col, label_col]]
            .dropna()
            .query(f"{label_col} in @LABELS")
            .reset_index(drop=True)
        )

        if df_eval.empty:
            raise ValueError(
                f"No hay filas válidas en '{label_col}'. "
                f"Las etiquetas deben ser POS, NEG o NEU."
            )

        texts = df_eval[text_col].tolist()
        if self._prep is not None:
            texts = [self._prep.clean(t) for t in texts]

        logger.info("Ejecutando inferencia sobre %d muestras…", len(texts))
        t0 = time.perf_counter()
        preds = self._clf.predict_batch(texts)
        elapsed = time.perf_counter() - t0
        logger.info("Inferencia completada en %.2fs (%.1f tweets/s)",
                    elapsed, len(texts) / elapsed)

        y_true = df_eval[label_col].tolist()
        y_pred = [p["label"] for p in preds]
        scores = [p["score"] for p in preds]

        acc    = round(accuracy_score(y_true, y_pred), 4)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=LABELS, zero_division=0
        )
        f1_macro = round(float(f1.mean()), 4)

        per_class = {
            lbl: {
                "precision": round(float(prec[i]), 4),
                "recall":    round(float(rec[i]),  4),
                "f1":        round(float(f1[i]),   4),
                "support":   int(y_true.count(lbl)),
            }
            for i, lbl in enumerate(LABELS)
        }

        cm = confusion_matrix(y_true, y_pred, labels=LABELS).tolist()

        df_preds = df_eval.copy()
        df_preds["pred_label"] = y_pred
        df_preds["pred_score"] = scores
        df_preds["correct"]    = [t == p for t, p in zip(y_true, y_pred)]

        return {
            "summary": {
                "n_samples":    len(y_true),
                "accuracy":     acc,
                "f1_macro":     f1_macro,
                "elapsed_s":    round(elapsed, 3),
                "tweets_per_s": round(len(texts) / elapsed, 1),
            },
            "per_class":       per_class,
            "confusion_matrix": cm,
            "labels":          LABELS,
            "predictions":     df_preds,
        }

    # ── Guardado ──────────────────────────────────────────────────────────────

    def save(self, report: dict, path: str | Path = "data/processed/evaluation.json") -> Path:
        """
        Guarda el resumen del reporte (sin el DataFrame) en un JSON.

        Args:
            report: Resultado devuelto por :meth:`evaluate`.
            path:   Ruta destino del JSON.

        Returns:
            Path al archivo creado.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        serializable = {
            k: v for k, v in report.items() if k != "predictions"
        }
        path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Reporte guardado en %s", path)
        return path

    # ── Impresión rápida ──────────────────────────────────────────────────────

    @staticmethod
    def print_report(report: dict) -> None:
        """Imprime un resumen legible en consola."""
        s = report["summary"]
        pc = report["per_class"]
        cm = report["confusion_matrix"]
        labels = report["labels"]

        print(f"\n{'═' * 52}")
        print(f"  BASELINE — RoBERTuito")
        print(f"{'═' * 52}")
        print(f"  Muestras   : {s['n_samples']}")
        print(f"  Accuracy   : {s['accuracy']:.4f}")
        print(f"  F1 macro   : {s['f1_macro']:.4f}  ← métrica principal")
        print(f"  Tiempo     : {s['elapsed_s']:.2f}s  ({s['tweets_per_s']:.1f} tweets/s)")
        print(f"{'─' * 52}")
        print(f"  {'Clase':<6}  {'Precision':>9}  {'Recall':>7}  {'F1':>6}  {'Support':>7}")
        print(f"{'─' * 52}")
        for lbl in labels:
            m = pc[lbl]
            print(
                f"  {lbl:<6}  {m['precision']:>9.4f}  {m['recall']:>7.4f}"
                f"  {m['f1']:>6.4f}  {m['support']:>7}"
            )
        print(f"{'─' * 52}")
        print("  Matriz de confusión (filas=real, cols=pred):")
        header = "        " + "  ".join(f"{l:>5}" for l in labels)
        print(header)
        for lbl, row in zip(labels, cm):
            print(f"  {lbl:<6}  " + "  ".join(f"{v:>5}" for v in row))
        print(f"{'═' * 52}\n")
