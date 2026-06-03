"""
TweetCollector — carga y genera conjuntos de tweets para evaluación.

Fuentes soportadas:
  - CSV local con columna 'text'
  - HuggingFace: mrm8488/TASS2022 (evaluación del modelo preentrenado)
  - Datos sintéticos en español colombiano (pruebas rápidas sin conexión)

Nota: Como usamos robertuito ya preentrenado, los datos aquí NO son
para entrenamiento, solo para evaluación y el dashboard de monitoreo.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Mapa de etiquetas TASS → formato robertuito (POS / NEG / NEU)
TASS_LABEL_MAP: dict[str, str] = {
    "P":    "POS",
    "P+":   "POS",
    "N":    "NEG",
    "N+":   "NEG",
    "NEU":  "NEU",
    "NONE": "NEU",   # sin sentimiento marcado → neutro
}


class TweetCollector:
    """
    Recolector de tweets para evaluación del modelo robertuito.

    Ejemplo::

        collector = TweetCollector()

        # Desde CSV propio
        df_csv = collector.fetch_from_csv("data/raw/mis_tweets.csv")

        # Dataset de evaluación oficial (TASS 2022)
        df_tass = collector.fetch_sample_dataset()

        # 50 tweets colombianos para prueba rápida sin internet
        df_mock = collector.fetch_mock_data()
    """

    # ── CSV local ─────────────────────────────────────────────────────────────

    def fetch_from_csv(self, path: str | Path) -> pd.DataFrame:
        """
        Carga tweets desde un CSV local.

        Args:
            path: Ruta al archivo CSV. Debe contener al menos columna 'text'.

        Returns:
            DataFrame con columna 'text' (y 'label' en POS/NEG/NEU si existía).

        Raises:
            FileNotFoundError: Si el archivo no existe.
            ValueError:        Si falta la columna 'text'.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"CSV no encontrado: {path}")

        df = pd.read_csv(path)

        if "text" not in df.columns:
            raise ValueError(
                f"El CSV '{path.name}' no tiene columna 'text'. "
                f"Columnas disponibles: {list(df.columns)}"
            )

        # Normalizar etiquetas si el CSV trae una columna 'label'
        if "label" in df.columns:
            df["label"] = (
                df["label"]
                .astype(str)
                .str.upper()
                .map(lambda x: TASS_LABEL_MAP.get(x, x))
            )

        df = df.dropna(subset=["text"]).reset_index(drop=True)
        logger.info("CSV cargado: %d tweets desde '%s'", len(df), path.name)

        # 'text' siempre primera columna
        other_cols = [c for c in df.columns if c != "text"]
        return df[["text"] + other_cols]

    # ── HuggingFace TASS2022 ──────────────────────────────────────────────────

    def fetch_sample_dataset(
        self,
        split: str = "test",
        max_samples: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Descarga mrm8488/TASS2022 de HuggingFace como conjunto de evaluación.

        TASS 2022 contiene tweets en español etiquetados con polaridad,
        ideal para medir el baseline de robertuito sin necesidad de entrenar.

        Args:
            split:       Split a descargar: 'train', 'validation' o 'test'.
            max_samples: Si se indica, retorna una muestra aleatoria de ese tamaño.

        Returns:
            DataFrame con columnas 'text' y 'label' (POS / NEG / NEU).
        """
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "El paquete 'datasets' no está instalado.\n"
                "Ejecuta: pip install datasets"
            ) from exc

        logger.info("Descargando mrm8488/TASS2022 (split='%s')…", split)
        raw = load_dataset("mrm8488/TASS2022", split=split, trust_remote_code=True)
        df = raw.to_pandas()

        # Detectar columna de texto (varía por versión del dataset)
        text_col = next(
            (c for c in ("text", "tweet", "sentence", "content") if c in df.columns),
            df.columns[0],
        )
        df = df.rename(columns={text_col: "text"})

        # Normalizar etiquetas → POS / NEG / NEU
        if "label" in df.columns:
            df["label"] = (
                df["label"]
                .astype(str)
                .str.upper()
                .map(lambda x: TASS_LABEL_MAP.get(x, x))
            )

        if max_samples and max_samples < len(df):
            df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)

        df = df.dropna(subset=["text"]).reset_index(drop=True)
        logger.info("TASS2022 cargado: %d ejemplos (split='%s')", len(df), split)

        priority = ["text", "label"]
        other_cols = [c for c in df.columns if c not in priority]
        return df[priority + other_cols]

    # ── Datos de prueba (mock) ─────────────────────────────────────────────────

    def fetch_mock_data(self) -> pd.DataFrame:
        """
        Genera 50 tweets de ejemplo en español colombiano para pruebas rápidas.

        Cubre los tres sentimientos (POS / NEG / NEU) con vocabulario
        representativo de Colombia. Las etiquetas son referencia humana
        aproximada —pueden diferir de la predicción del modelo.

        Returns:
            DataFrame con columnas 'text' y 'label'.
        """
        records: list[tuple[str, str]] = [
            # ── Positivos (17) ─────────────────────────────────────────────────
            ("¡Qué chimba de concierto estuvo anoche en Bogotá! 🔥 #Reggaeton",               "POS"),
            ("El desfile de silleteros en Medellín siempre me hace llorar de emoción 🌸",     "POS"),
            ("Parcero conseguí trabajo en la empresa que soñé, ¡lo logramos!",                "POS"),
            ("La empanada de pipián de mi abuela es lo mejor del mundo, no hay debate",       "POS"),
            ("¡Bacano el partido de hoy! Colombia clasificó 🇨🇴⚽",                           "POS"),
            ("Me siento teso después de terminar el bootcamp, no fue fácil pero valió",       "POS"),
            ("El café colombiano no tiene comparación, eso sí es calidad pura ☕",             "POS"),
            ("Qué chévere reencontrarme con los amigos del colegio después de tanto tiempo",  "POS"),
            ("El nuevo álbum de Karol G está una chimba, no para de sonar en mi casa 🎵",    "POS"),
            ("Gracias a todos por el apoyo, la comunidad colombiana es lo mejor ❤️",          "POS"),
            ("Por fin salió el sol en Bogotá después de semanas de lluvia ☀️",                "POS"),
            ("¡Qué verraquera! Mi startup fue seleccionada para el programa de Ruta N",      "POS"),
            ("El aguardiente antioqueño en fiestas es tradición que no se toca 🥃",           "POS"),
            ("Hoy cumplí cinco años en el trabajo y me renovaron contrato, ¡buena nota!",    "POS"),
            ("La arepa con queso recién hecha no la supera nadie, amor puro 😍",              "POS"),
            ("¡Chévere ver que más emprendedores colombianos llegan a Silicon Valley!",       "POS"),
            ("El carnaval de Barranquilla estuvo espectacular, qué energía tan bacana 🎭",   "POS"),
            # ── Negativos (16) ─────────────────────────────────────────────────
            ("Qué mamera el trancón en la autopista norte, llevo dos horas sin moverme",     "NEG"),
            ("Me robaron el celular en TransMilenio otra vez, esto ya es tenaz",              "NEG"),
            ("Harto del servicio pésimo en ese restaurante, nunca vuelvo",                   "NEG"),
            ("La factura del acueducto subió un 30 por ciento, es una barbaridad",           "NEG"),
            ("Qué tristeza ver el río Bogotá tan contaminado, no aprendemos nada",           "NEG"),
            ("Me tienen enguayabado con tanta reunión que pudo ser un correo",               "NEG"),
            ("El sistema de salud dejó a mi abuela esperando seis meses para cirugía",       "NEG"),
            ("Qué tenaz la inseguridad en el barrio, ya no se puede ni salir de noche",      "NEG"),
            ("La corrupción en este país no tiene cura, da una rabia horrible",              "NEG"),
            ("Reprobé el examen de admisión, me siento muy mal después de tanto esfuerzo",  "NEG"),
            ("Se fue la luz tres veces hoy y perdí todo el trabajo del día, una mamera",     "NEG"),
            ("El bus llegó 45 minutos tarde y llegué tarde a la entrevista, qué pena",       "NEG"),
            ("Qué mal servicio al cliente, te tienen esperando horas y nunca resuelven",     "NEG"),
            ("La inflación no para, el mercado cuesta el doble que hace un año",             "NEG"),
            ("Se me dañó el computador dos días antes de entregar el proyecto, horrible",    "NEG"),
            ("Otra vez cortaron el agua sin avisar, es que no hay respeto por la gente",     "NEG"),
            # ── Neutros (17) ───────────────────────────────────────────────────
            ("Hoy es lunes, hay que ir a trabajar como todos los días",                      "NEU"),
            ("El partido terminó 1-1, ninguno de los dos equipos convenció",                 "NEU"),
            ("Mañana hay paro de transporte en la ciudad según las noticias",                "NEU"),
            ("El gobierno anunció nuevas medidas para el sector agrícola",                   "NEU"),
            ("Según el DANE, la economía creció un 2 por ciento el último trimestre",        "NEU"),
            ("El vuelo Bogotá-Miami tiene una duración aproximada de cuatro horas",          "NEU"),
            ("La temperatura en Medellín esta semana oscilará entre 18 y 26 grados",        "NEU"),
            ("La biblioteca pública abre de lunes a sábado de 8 am a 6 pm",                 "NEU"),
            ("El nuevo metro de Bogotá tendrá su primera línea lista en 2028",              "NEU"),
            ("El dólar cerró hoy en 3.950 pesos, sin cambios significativos",               "NEU"),
            ("La Feria Internacional del Libro de Bogotá se realizará en abril",            "NEU"),
            ("Mañana habrá simulacro de evacuación en varios edificios de la ciudad",       "NEU"),
            ("El congreso debate hoy la reforma tributaria en segundo debate",               "NEU"),
            ("La app del banco tiene una actualización disponible en la tienda",             "NEU"),
            ("Se realizará censo de población en todos los municipios del país",             "NEU"),
            ("El estadio El Campín tiene capacidad para 36.000 personas",                   "NEU"),
            ("El ICFES publicó los resultados de las pruebas del segundo semestre",         "NEU"),
        ]

        df = pd.DataFrame(records, columns=["text", "label"])
        logger.info("Mock dataset generado: %d tweets", len(df))
        return df
