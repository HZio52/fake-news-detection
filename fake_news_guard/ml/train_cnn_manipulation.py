"""
Optional lightweight CNN for coarse "digital artifact" scoring.

This is a **proxy** task (high-frequency residual patterns) so you get a working
CNN pipeline locally without a curated manipulation dataset. Replace the
synthetic generator with real labeled splicing/copy-move/CNN-generated data for
production.

Saves: artifacts/manipulation_cnn.keras

Usage:
  python -m ml.train_cnn_manipulation
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping


def _synthetic_batch(n: int, size: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """
    Class 0: smooth low-frequency images (typical of clean screenshots scaled once).
    Class 1: repeated compress + sharpen + noise (amplifies blocking & halos).
    """
    x = np.zeros((n, size, size, 3), dtype=np.float32)
    y = np.zeros((n, 1), dtype=np.float32)
    half = n // 2
    for i in range(half):
        base = np.linspace(0, 1, size * size).reshape(size, size)
        img = np.stack([base, np.rot90(base), base * 0.5], axis=-1)
        x[i] = img
        y[i] = 0.0
    for i in range(half, n):
        noise = np.random.rand(size, size, 3).astype(np.float32)
        for _ in range(3):
            noise = tf.image.resize(noise, (size // 2, size // 2)).numpy()
            noise = tf.image.resize(noise, (size, size)).numpy()
        sharp = noise - tf.nn.avg_pool2d(noise[None, ...], 3, 1, "SAME")[0].numpy()
        x[i] = np.clip(sharp * 2.0 + 0.2 * np.random.randn(size, size, 3), 0, 1)
        y[i] = 1.0
    return x, y


def build_cnn(input_shape: tuple[int, int, int] = (96, 96, 3)) -> tf.keras.Model:
    """Compact CNN — MobileNet-sized depth is overkill for this synthetic toy task."""
    inp = layers.Input(shape=input_shape)
    x = layers.Rescaling(1.0)(inp)
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(x)
    x = layers.MaxPool2D()(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.MaxPool2D()(x)
    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    m = models.Model(inp, out)
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return m


def train(out_path: Path, epochs: int = 12, n_train: int = 2000) -> None:
    size = 96
    X, y = _synthetic_batch(n_train, size=size)
    split = int(0.85 * n_train)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = build_cnn((size, size, 3))
    es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=64,
        callbacks=[es],
        verbose=1,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)
    print(f"Saved manipulation CNN to {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("artifacts/manipulation_cnn.keras"))
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    train(args.out, epochs=args.epochs)


if __name__ == "__main__":
    main()
