"""API tests with a stubbed model registry — no artifact files required."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import create_app


@pytest.fixture
def stub_registry():
    """Return a fake registry that always outputs a fixed P(FAKE)."""
    reg = MagicMock()
    reg.predict_text_proba_fake = MagicMock(return_value=0.73)
    reg.predict_visual_proba_fake = MagicMock(return_value=None)
    reg.ensure_loaded = MagicMock()
    reg.load_cnn_if_available = MagicMock(return_value=None)
    with patch("app.services.prediction_service.get_registry", return_value=reg):
        yield reg


@pytest.mark.asyncio
async def test_health_ok():
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        r = await ac.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_predict_text_stub(stub_registry):
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        r = await ac.post(
            "/api/v1/predict/text",
            json={"text": "This is a long enough snippet of news text for the model to score."},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "FAKE"
    assert body["confidence"] == 73.0
    assert body["source"] == "text"


@pytest.mark.asyncio
async def test_predict_text_too_short(stub_registry):
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        r = await ac.post("/api/v1/predict/text", json={"text": "short"})
    assert r.status_code == 400
