"""API REST con FastAPI para inferencia de sentimiento con robertuito."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
from src.config import API_PORT, DEVICE, MODEL_NAME
from src.models import SentimentClassifier

classifier: SentimentClassifier | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global classifier
    classifier = SentimentClassifier.load(model_name=MODEL_NAME)
    yield
    classifier = None


app = FastAPI(
    title="API de Análisis de Sentimiento en Español",
    description=(
        "Inferencia de sentimiento usando **pysentimiento/robertuito-sentiment-analysis**, "
        "modelo preentrenado sobre tweets en español latinoamericano. "
        "Etiquetas: `POS` | `NEG` | `NEU`."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Monitoreo"])
async def health():
    """Verifica que la API y el modelo están operativos."""
    return HealthResponse(
        status="ok" if classifier is not None else "model_not_loaded",
        model=MODEL_NAME,
        device=DEVICE,
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inferencia"])
async def predict(request: PredictRequest):
    """Clasifica el sentimiento de un texto en español (POS / NEG / NEU)."""
    if classifier is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    result = classifier.predict(request.text)
    return PredictResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Inferencia"])
async def predict_batch(request: BatchPredictRequest):
    """Clasifica una lista de textos en español (máx. 64 por lote)."""
    if classifier is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    if len(request.texts) > 64:
        raise HTTPException(status_code=422, detail="Máximo 64 textos por lote")
    results = classifier.predict_batch(request.texts)
    return BatchPredictResponse(results=results)
