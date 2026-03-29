"""
OCR wrapper around pytesseract.

Windows: install Tesseract and optionally set `TESSERACT_CMD` or `Settings.tesseract_cmd`.
https://github.com/UB-Mannheim/tesseract/wiki
"""

from __future__ import annotations

import io
import logging

import pytesseract
from PIL import Image

from app.config import get_settings

logger = logging.getLogger(__name__)


def configure_tesseract() -> None:
    """Apply path from settings / environment once per process."""
    s = get_settings()
    import os

    cmd = s.tesseract_cmd or os.environ.get("TESSERACT_CMD")
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd


def extract_text_from_image_bytes(data: bytes, lang: str = "eng") -> str:
    """Run OCR on raw image bytes; returns empty string on failure."""
    configure_tesseract()
    try:
        img = Image.open(io.BytesIO(data))
        text = pytesseract.image_to_string(img, lang=lang)
        return text.strip()
    except Exception as e:  # noqa: BLE001 — OCR deps often misconfigured locally
        logger.error("OCR failed: %s", e)
        return ""
