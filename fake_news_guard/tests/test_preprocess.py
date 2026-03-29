"""Unit tests for shared preprocessing helpers."""

from ml.preprocess import build_document, clean_text


def test_clean_text_strips_urls_and_collapses_space():
    raw = "See https://example.com/a  for   more!!!  test@x.com"
    out = clean_text(raw)
    assert "https://" not in out
    assert "@" not in out
    assert "  " not in out


def test_build_document_merges_title_and_body():
    row = {"title": "  Headline  ", "text": "Body paragraph. "}
    assert build_document(row, "title", "text") == "Headline\nBody paragraph."
