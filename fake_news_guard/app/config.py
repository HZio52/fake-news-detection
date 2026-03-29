"""
Central configuration using pydantic-settings.

Environment variables override defaults — suitable for Docker / cloud deploys.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


# Project root: parent of `app/`
ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment and `.env` if present."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths to serialized models (created by training scripts under `ml/`)
    text_model_path: Path = ROOT_DIR / "artifacts" / "text_model_tfidf.joblib"
    lstm_model_path: Path = ROOT_DIR / "artifacts" / "text_model_lstm.keras"
    manipulation_cnn_path: Path = ROOT_DIR / "artifacts" / "manipulation_cnn.keras"

    # Which text backend to prefer: "tfidf" (default) or "lstm" if files exist
    text_backend: str = "tfidf"

    # OCR: optional explicit path to tesseract.exe on Windows
    tesseract_cmd: str | None = None

    # API
    api_title: str = "Fake News Guard API"
    cors_origins: list[str] = ["*"]

    # Heuristic weights when combining OCR text score with optional visual CNN score
    ocr_weight: float = 0.85
    visual_weight: float = 0.15


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton for dependency injection."""
    return Settings()
