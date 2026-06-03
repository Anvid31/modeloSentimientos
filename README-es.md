# ModeloSentimientos

Sistema de **análisis de sentimientos para texto en español** (con enfoque en español latinoamericano/colombiano). Clasifica textos en tres categorías: **POS** (positivo), **NEG** (negativo) y **NEU** (neutro).

---

## ¿Qué hace?

Usa el modelo **RoBERTuito** ([`pysentimiento/robertuito-sentiment-analysis`](https://huggingface.co/pysentimiento/robertuito-sentiment-analysis)), un transformer pre-entrenado en tweets en español, para inferir el sentimiento de cualquier texto.

Ejemplos:
- _"Que chimba de dia"_ → **POS** (positivo)
- _"Que mamera todo esto"_ → **NEG** (negativo)
- _"Hoy es martes"_ → **NEU** (neutro)

---

## Componentes del sistema

El proyecto tiene **4 formas de uso**:

| Componente | Puerto | Descripción |
|---|---|---|
| **API REST** (FastAPI) | `8000` | Endpoints `/predict`, `/predict/batch`, `/health` |
| **Dashboard** (Streamlit) | `8501` | UI interactiva con 3 pestañas |
| **Módulo Python** (`src/`) | — | Librería reutilizable (clasificador, preprocesador, evaluador, colector) |
| **Notebooks Jupyter** | — | EDA y evaluación baseline |

---

## Arquitectura del proyecto

```
modeloSentimientos/
├── api/                          # API REST con FastAPI
│   ├── main.py                   # App FastAPI, endpoints, lifespan
│   └── schemas.py                # Modelos Pydantic (request/response)
├── app/
│   └── streamlit_app.py          # Dashboard interactivo Streamlit
├── data/
│   ├── raw/                      # Datos crudos (CSV, etc.)
│   └── processed/                # Resultados de evaluación (JSON)
├── models/                       # Checkpoints del modelo (no versionados)
├── notebooks/
│   ├── 01_eda.ipynb              # Análisis exploratorio del dataset TASS 2022
│   └── 01_exploracion.ipynb      # Baseline con RoBERTuito
├── src/                          # Núcleo de la aplicación
│   ├── config.py                 # Configuración centralizada desde .env
│   ├── collector.py              # Carga de datos (CSV, HuggingFace, mock)
│   ├── preprocessor.py           # Limpieza y normalización de texto
│   ├── evaluator.py              # Métricas y reportes (sklearn)
│   └── models/
│       └── sentiment_classifier.py  # Wrapper alrededor de pysentimiento
├── tests/                        # Tests con pytest (mockeando el modelo)
│   ├── conftest.py               # Fixtures compartidos
│   ├── test_classifier.py        # Tests del clasificador
│   ├── test_collector.py         # Tests del colector de datos
│   ├── test_preprocessor.py      # Tests del preprocesador
│   ├── test_evaluator.py         # Tests del evaluador
│   └── test_api.py               # Tests de la API REST
├── Dockerfile                    # Imagen Docker multi-etapa
├── docker-compose.yml            # Orquestación API + Streamlit
├── requirements.txt              # Dependencias Python
├── setup.sh                      # Script de instalación del entorno
└── run.sh                        # Script para ejecutar servicios
```

---

## Flujo de datos

1. **`src/config.py`** carga variables de entorno desde `.env`
2. **`src/models/sentiment_classifier.py`** crea el analizador vía `pysentimiento.create_analyzer()`
3. **`src/preprocessor.py`** limpia el texto (URLs, menciones, hashtags, emojis, caracteres repetidos)
4. **`src/collector.py`** obtiene datos de CSV, HuggingFace Datasets o datos mock
5. **`src/evaluator.py`** ejecuta inferencia + calcula métricas con scikit-learn
6. **`api/main.py`** expone el clasificador vía REST
7. **`app/streamlit_app.py`** ofrece interfaz gráfica con 3 pestañas

---

## Tecnologías usadas

| Categoría | Librerías |
|---|---|
| **Modelo** | `pysentimiento` >=0.7, `transformers` >=4.30, `torch` >=2.0 |
| **API** | `fastapi` >=0.111.0, `uvicorn` >=0.30.1, `pydantic` >=2.7.3 |
| **UI** | `streamlit` >=1.35.0, `plotly` >=5.22.0 |
| **Datos** | `pandas`, `numpy`, `datasets` >=2.19.0 (HuggingFace) |
| **Métricas** | `scikit-learn` >=1.4 |
| **Tests** | `pytest` >=8.2.2, `pytest-cov` >=5.0.0 |
| **Infra** | `Docker`, `docker-compose`, `python-dotenv` |

---

## Clases principales

### `SentimentClassifier` (`src/models/sentiment_classifier.py`)
- `load(model_name)` — Carga el modelo vía pysentimiento (class method)
- `predict(text)` — Clasifica un texto → `{label, score, probabilities}`
- `predict_batch(texts)` — Clasifica una lista de textos

### `TweetPreprocessor` (`src/preprocessor.py`)
- `clean(text)` — Limpia: RT, URLs, menciones, hashtags, emojis, caracteres repetidos
- `process_batch(df, text_col, output_col, inplace)` — Limpia una columna de DataFrame

### `TweetCollector` (`src/collector.py`)
- `fetch_from_csv(path)` — Carga datos desde CSV
- `fetch_sample_dataset(split, max_samples)` — Carga TASS 2022 desde HuggingFace
- `fetch_mock_data()` — Genera 50 tweets colombianos de prueba

### `ModelEvaluator` (`src/evaluator.py`)
- `evaluate(df, text_col, label_col)` — Accuracy, F1 macro, precisión/recall por clase, matriz de confusión
- `save(report, path)` — Guarda reporte a JSON
- `print_report(report)` — Imprime reporte en consola

---

## Configuración

Variables de entorno (`.env`):

| Variable | Default | Descripción |
|---|---|---|
| `MODEL_NAME` | `pysentimiento/robertuito-sentiment-analysis` | ID del modelo en HuggingFace |
| `DEVICE` | `cpu` | `cpu`, `cuda` o `mps` |
| `BATCH_SIZE` | `32` | Tamaño de lote para inferencia |
| `API_HOST` | `0.0.0.0` | Dirección de bind de la API |
| `API_PORT` | `8000` | Puerto de la API |
| `API_WORKERS` | `1` | Workers de uvicorn |
| `HF_HOME` | `.cache/huggingface` | Carpeta de caché del modelo |

---

## Cómo ejecutar

### Local
```bash
./setup.sh                    # Instala entorno (CPU)
source .venv/bin/activate
./run.sh                      # API (8000) + Streamlit (8501)
./run.sh --api                # Solo API
./run.sh --ui                 # Solo Streamlit
```

### Docker
```bash
docker compose up --build     # API + Streamlit
# API docs: http://localhost:8000/docs
# Dashboard: http://localhost:8501
```

### Tests
```bash
pytest                          # Todos los tests
pytest --cov=src --cov=api      # Con cobertura
pytest tests/test_api.py -v     # Archivo específico
```

---

## Tests

5 archivos con ~110 tests, todos usando mocking para evitar cargar el modelo real:

| Archivo | Lo que prueba |
|---|---|
| `test_classifier.py` | Carga del modelo, formato de predicción, edge cases |
| `test_collector.py` | Carga de CSV, mapeo de etiquetas, datos mock |
| `test_preprocessor.py` | Cada etapa de limpieza por separado, batch processing |
| `test_api.py` | Endpoints, validación de entrada, esquemas de respuesta |
| `test_evaluator.py` | Métricas, matriz de confusión, guardado JSON, edge cases |

---

## Notas importantes

- **No entrena el modelo**: usa RoBERTuito pre-entrenado tal cual (inferencia + evaluación).
- Los datos mock contienen vocabulario colombiano auténtico.
- El proyecto está diseñado para ser un baseline / herramienta de análisis, no para producción con fine-tuning.
- Los pesos del modelo no se versionan en Git; se descargan bajo demanda desde HuggingFace Hub.
- Los datos crudos no se versionan en Git (se recomienda DVC o almacenamiento externo).
