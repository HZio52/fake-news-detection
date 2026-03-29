"""
Lazy-loaded model registry — avoids importing TensorFlow until an LSTM/CNN path is used.

Thread-safety: FastAPI runs sync endpoints in a threadpool; joblib/sklearn pipelines
are generally safe for read-only `predict_proba`. For high concurrency, serve behind
gunicorn workers or switch to ONNX.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

BackendName = Literal["tfidf", "lstm"]


@dataclass
class TextModelBundle:
    """Holds whichever text backend is active."""

    backend: BackendName
    sklearn_pipe: Any | None = None
    keras_model: Any | None = None


class ModelRegistry:
    """Singleton-style registry; call `ensure_loaded()` at startup or first request."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._text: TextModelBundle | None = None
        self._cnn: Any | None = None
        self._cnn_failed = False

    def ensure_loaded(self) -> None:
        """Load text model (TF-IDF preferred unless settings say lstm and file exists)."""
        if self._text is not None:
            return
        s = self._settings
        use_lstm = s.text_backend.lower() == "lstm" and s.lstm_model_path.is_file()
        if use_lstm:
            import tensorflow as tf

            self._text = TextModelBundle(
                backend="lstm",
                keras_model=tf.keras.models.load_model(s.lstm_model_path),
            )
            logger.info("Loaded LSTM text model from %s", s.lstm_model_path)
            return
        if not s.text_model_path.is_file():
            raise FileNotFoundError(
                f"Text model not found at {s.text_model_path}. "
                "Run: python -m ml.generate_sample_dataset && python -m ml.train_nlp_tfidf --data ml/data/sample_fake_news.csv"
            )
        pipe = joblib.load(s.text_model_path)
        self._text = TextModelBundle(backend="tfidf", sklearn_pipe=pipe)
        logger.info("Loaded TF-IDF pipeline from %s", s.text_model_path)

    def predict_text_proba_fake(self, text: str) -> float:
        """
        Return probability of class FAKE in [0, 1].

        Sklearn pipeline: class order [REAL, FAKE] -> proba[:,1] is P(fake).
        Keras: single sigmoid output = P(fake).
        """
        self.ensure_loaded()
        assert self._text is not None
        if self._text.backend == "tfidf":
            proba = self._text.sklearn_pipe.predict_proba([text])
            return float(proba[0, 1])
        arr = np.array([[text]], dtype=object)
        p = float(self._text.keras_model.predict(arr, verbose=0)[0, 0])
        return p

    def load_cnn_if_available(self) -> Any | None:
        """Optional manipulation CNN; failures are logged once and ignored."""
        if self._cnn_failed:
            return None
        if self._cnn is not None:
            return self._cnn
        path = self._settings.manipulation_cnn_path
        if not path.is_file():
            return None
        try:
            import tensorflow as tf

            self._cnn = tf.keras.models.load_model(path)
            logger.info("Loaded manipulation CNN from %s", path)
        except Exception as e:  # noqa: BLE001 — best effort optional model
            logger.warning("Could not load manipulation CNN: %s", e)
            self._cnn_failed = True
            return None
        return self._cnn

    def predict_visual_proba_fake(self, image_rgb: np.ndarray) -> float | None:
        """
        Run optional CNN on a float32 RGB array shaped (H, W, 3) in [0,1].

        Returns None if no model.
        """
        cnn = self.load_cnn_if_available()
        if cnn is None:
            return None
        import tensorflow as tf

        x = tf.image.resize(image_rgb, (96, 96))
        x = tf.expand_dims(x, 0)
        return float(cnn.predict(x, verbose=0)[0, 0])


_registry: ModelRegistry | None = None


def get_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry
