"""
Versioned JSON API for text, image, and generic file uploads.

All routes return the same `PredictionResponse` shape for easy client integration.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.api.v1.schemas import PredictionResponse, TextPredictRequest
from app.services.prediction_service import predict_from_file_bytes, predict_from_image_bytes, predict_from_text
from ml.preprocess import clean_text

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1")


def _to_response(r) -> PredictionResponse:
    return PredictionResponse(
        label=r.label,
        confidence=r.confidence,
        prob_fake=r.prob_fake,
        source=r.source,
        detail=r.detail,
    )


@router.post("/predict/text", response_model=PredictionResponse)
async def predict_text_endpoint(body: TextPredictRequest) -> PredictionResponse:
    """Score cleaned user text with the active NLP model."""
    merged = body.text if not body.title else f"{clean_text(body.title)}\n{clean_text(body.text)}"
    try:
        r = await run_in_threadpool(predict_from_text, merged)
        return _to_response(r)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


@router.post("/predict/image", response_model=PredictionResponse)
async def predict_image_endpoint(file: UploadFile = File(...)) -> PredictionResponse:
    """OCR + optional CNN blend for screenshots and social cards."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")
    try:
        r = await run_in_threadpool(predict_from_image_bytes, data, file.filename)
        return _to_response(r)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


@router.post("/predict/file", response_model=PredictionResponse)
async def predict_file_endpoint(file: UploadFile = File(...)) -> PredictionResponse:
    """PDF / DOCX / TXT / image — text extraction then NLP (and CNN for images)."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")
    try:
        r = await run_in_threadpool(predict_from_file_bytes, data, file.filename)
        return _to_response(r)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


@router.get("/health")
async def health() -> dict:
    """Liveness probe; does not load heavy models."""
    return {"status": "ok"}
