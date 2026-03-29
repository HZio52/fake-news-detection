"""
Orchestrates NLP + optional visual CNN into API-facing predictions.

Label convention:
  - prob_fake = P(FAKE) in [0, 1]
  - API returns label REAL/FAKE and confidence = max(p, 1-p) * 100
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.config import get_settings
from app.core.model_registry import get_registry
from app.services.document_parser import extract_text_from_upload, pil_image_from_bytes, sniff_kind
from app.services.ocr_service import extract_text_from_image_bytes
from ml.preprocess import clean_text

logger = logging.getLogger(__name__)

Label = Literal["REAL", "FAKE"]


@dataclass
class PredictionResult:
    label: Label
    confidence: float
    prob_fake: float
    source: str
    detail: dict


def _probs_to_label(prob_fake: float) -> tuple[Label, float]:
    """Map probability to discrete label and calibrated confidence in percent."""
    if prob_fake >= 0.5:
        return "FAKE", round(prob_fake * 100, 2)
    return "REAL", round((1.0 - prob_fake) * 100, 2)


def predict_from_text(raw: str) -> PredictionResult:
    text = clean_text(raw)
    if len(text) < 20:
        raise ValueError("Text too short after cleaning — supply at least ~20 characters.")
    reg = get_registry()
    prob_fake = reg.predict_text_proba_fake(text)
    label, conf = _probs_to_label(prob_fake)
    return PredictionResult(
        label=label,
        confidence=conf,
        prob_fake=round(prob_fake, 4),
        source="text",
        detail={"chars": len(text)},
    )


def predict_from_image_bytes(data: bytes, filename: str | None = None) -> PredictionResult:
    """
    OCR-first pipeline; optional CNN provides a weak prior blended in settings.

    If OCR yields little text, we still return visual-only score when CNN exists,
    otherwise raise to avoid silent bogus predictions.
    """
    reg = get_registry()
    settings = get_settings()
    ocr_text = extract_text_from_image_bytes(data)
    ocr_clean = clean_text(ocr_text)
    img = pil_image_from_bytes(data)
    arr = np.asarray(img, dtype=np.float32) / 255.0

    visual_p: float | None = reg.predict_visual_proba_fake(arr)

    if len(ocr_clean) >= 40:
        text_p = reg.predict_text_proba_fake(ocr_clean)
        if visual_p is not None:
            prob_fake = settings.ocr_weight * text_p + settings.visual_weight * visual_p
            source = "ocr+cnn"
        else:
            prob_fake = text_p
            source = "ocr"
        label, conf = _probs_to_label(prob_fake)
        return PredictionResult(
            label=label,
            confidence=conf,
            prob_fake=round(prob_fake, 4),
            source=source,
            detail={"ocr_chars": len(ocr_clean), "visual_score": visual_p},
        )

    if visual_p is not None:
        label, conf = _probs_to_label(visual_p)
        return PredictionResult(
            label=label,
            confidence=conf,
            prob_fake=round(visual_p, 4),
            source="cnn_only",
            detail={"ocr_chars": len(ocr_clean), "warning": "little_ocr_text"},
        )

    raise ValueError(
        "Could not extract enough text from image and no manipulation CNN is available. "
        "Install Tesseract or train the optional CNN."
    )


def predict_from_file_bytes(data: bytes, filename: str | None) -> PredictionResult:
    """Route uploaded file to parsers; images use same path as `/predict/image`."""
    kind = sniff_kind(filename, data)
    if kind == "image":
        return predict_from_image_bytes(data, filename)

    def ocr(b: bytes) -> str:
        return extract_text_from_image_bytes(b)

    text, src = extract_text_from_upload(filename, data, ocr)
    text = clean_text(text)
    if len(text) < 30:
        raise ValueError("Extracted text is too short — file may be empty or scanned without OCR.")
    reg = get_registry()
    prob_fake = reg.predict_text_proba_fake(text)
    label, conf = _probs_to_label(prob_fake)
    return PredictionResult(
        label=label,
        confidence=conf,
        prob_fake=round(prob_fake, 4),
        source=f"file:{src}",
        detail={"extracted_chars": len(text)},
    )
