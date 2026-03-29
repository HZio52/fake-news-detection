"""Pydantic models shared by v1 endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class TextPredictRequest(BaseModel):
    """Raw news body (and optional headline) for direct NLP scoring."""

    text: str = Field(..., min_length=1, description="Full article or post text")
    title: str | None = Field(None, description="Optional headline merged like training CSVs")


class PredictionResponse(BaseModel):
    """Unified API response for all modalities."""

    label: Literal["REAL", "FAKE"]
    confidence: float = Field(..., description="Percent confidence in the predicted label")
    prob_fake: float = Field(..., description="Raw P(FAKE) in [0,1]")
    source: str = Field(..., description="How the score was produced, e.g. text, ocr, file:pdf")
    detail: dict[str, Any] = Field(default_factory=dict)
