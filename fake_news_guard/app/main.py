"""
Fake News Guard — FastAPI application factory.

Run locally:
  cd fake_news_guard
  python run.py

Or:
  uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Ensure project root (parent of `app/`) is importable for `ml.*` training utilities.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.api.v1.routes import router as v1_router
from app.config import get_settings
from app.core.model_registry import get_registry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Warm up models once at startup; log clearly if artifacts are missing."""
    try:
        get_registry().ensure_loaded()
        logger.info("Text model loaded successfully.")
    except FileNotFoundError as e:
        logger.warning("Startup: %s", e)
    yield


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title=s.api_title, version="1.0.0", lifespan=_lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=s.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(v1_router)

    static_dir = _ROOT / "static"
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def spa() -> str:
        index = _ROOT / "templates" / "index.html"
        if index.is_file():
            return index.read_text(encoding="utf-8")
        return "<h1>Fake News Guard</h1><p>Missing templates/index.html</p>"

    return app


app = create_app()
