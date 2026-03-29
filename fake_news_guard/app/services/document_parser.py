"""
Extract plain text from PDF, DOCX, TXT, and common image formats.

PDF: tries pdfplumber first (better layout), falls back to PyPDF2.
DOCX: python-docx paragraphs.
TXT: chardet for unknown encodings on Windows.
Images: delegated to OCR service (not imported here to keep PDF deps optional in tests).
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import chardet
from docx import Document
from PIL import Image

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


def _read_txt(raw: bytes) -> str:
    """Decode text files; detect encoding when UTF-8 fails."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        guess = chardet.detect(raw)
        enc = guess.get("encoding") or "latin-1"
        return raw.decode(enc, errors="replace")


def extract_text_from_pdf(data: bytes) -> str:
    chunks: list[str] = []
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                if t.strip():
                    chunks.append(t)
        if chunks:
            return "\n\n".join(chunks)
    except Exception as e:  # noqa: BLE001
        logger.debug("pdfplumber failed: %s", e)

    from PyPDF2 import PdfReader

    reader = PdfReader(io.BytesIO(data))
    for page in reader.pages:
        t = page.extract_text() or ""
        if t.strip():
            chunks.append(t)
    return "\n\n".join(chunks)


def extract_text_from_docx(data: bytes) -> str:
    doc = Document(io.BytesIO(data))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def sniff_kind(filename: str | None, data: bytes) -> str:
    """Return one of: pdf, docx, txt, image, unknown."""
    ext = Path(filename or "").suffix.lower()
    if ext == ".pdf" or data[:4] == b"%PDF":
        return "pdf"
    # Rely on extension for Office Open XML — other ZIP formats share the PK magic.
    if ext == ".docx":
        return "docx"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext == ".txt" or ext == ".md" or ext == ".csv":
        return "txt"
    # Magic bytes for images
    if data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"\xff\xd8":
        return "image"
    return "unknown"


def extract_text_from_upload(filename: str | None, data: bytes, ocr_extract) -> tuple[str, str]:
    """
    Unified extraction. `ocr_extract` is callable(bytes) -> str injected to avoid circular imports.

    Returns (text, source_kind).
    """
    kind = sniff_kind(filename, data)
    if kind == "pdf":
        return extract_text_from_pdf(data), "pdf"
    if kind == "docx":
        return extract_text_from_docx(data), "docx"
    if kind == "txt":
        return _read_txt(data), "txt"
    if kind == "image":
        return ocr_extract(data), "image_ocr"
    # Last resort: try UTF-8 text
    try:
        t = _read_txt(data)
        if len(t.strip()) > 50:
            return t, "txt_guess"
    except Exception:  # noqa: BLE001
        pass
    raise ValueError(f"Unsupported or empty file type (kind={kind}).")


def pil_image_from_bytes(data: bytes) -> Image.Image:
    """Open PIL image from upload bytes (RGB for downstream CNN)."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return img
