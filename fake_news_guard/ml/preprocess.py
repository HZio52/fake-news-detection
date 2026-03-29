"""
Shared text preprocessing for training and inference.

Keeps one canonical cleaning path so train/serve skew stays minimal.
"""

from __future__ import annotations

import re
import unicodedata


# URLs, emails, and excessive whitespace hurt TF-IDF stability; strip them lightly.
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\S+@\S+")
_MULTI_SPACE = re.compile(r"\s+")


def normalize_unicode(text: str) -> str:
    """NFKC normalization for consistent tokenization across platforms."""
    return unicodedata.normalize("NFKC", text)


def clean_text(raw: str) -> str:
    """
    Normalize and lightly denoise user-facing news text.

    We avoid aggressive stemming here: linear models + char n-grams in the
    vectorizer already capture morphology well enough for this use case.
    """
    if not raw or not isinstance(raw, str):
        return ""
    t = normalize_unicode(raw)
    t = _URL_RE.sub(" ", t)
    t = _EMAIL_RE.sub(" ", t)
    t = _MULTI_SPACE.sub(" ", t).strip()
    return t


def build_document(row: dict, title_key: str, text_key: str) -> str:
    """
    Merge title and body the same way at train and predict time.

    Many Kaggle fake-news CSVs use `title` + `text` separately; concatenating
    with a newline preserves both signals for the vectorizer.
    """
    title = clean_text(str(row.get(title_key, "") or ""))
    body = clean_text(str(row.get(text_key, "") or ""))
    if title and body:
        return f"{title}\n{body}"
    return title or body
