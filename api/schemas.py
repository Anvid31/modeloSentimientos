"""Schemas Pydantic para la API de sentimiento (robertuito)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=512,
        examples=["¡Qué chimba de evento, muy bacano todo!"],
    )


class PredictResponse(BaseModel):
    label: str = Field(..., examples=["POS"])
    score: float = Field(..., ge=0.0, le=1.0, examples=[0.9731])
    probabilities: dict[str, float] = Field(
        ..., examples=[{"POS": 0.9731, "NEG": 0.0134, "NEU": 0.0135}]
    )


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=64)


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
