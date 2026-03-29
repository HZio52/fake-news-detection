"""
Train a compact bidirectional LSTM on the same CSV schema as `train_nlp_tfidf`.

Uses TensorFlow/Keras + Keras TextVectorization for a self-contained deep baseline.
Slower than TF-IDF but satisfies the LSTM requirement without external BERT downloads.

Usage:
  python -m ml.train_nlp_lstm --data ml/data/WELFake_Dataset.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

from ml.preprocess import build_document
from ml.train_nlp_tfidf import _detect_columns, _normalize_labels


def train(data_path: Path, artifact_dir: Path, epochs: int = 8, batch_size: int = 64) -> None:
    df = pd.read_csv(data_path)
    title_col, text_col, label_col = _detect_columns(df)
    y = _normalize_labels(df[label_col]).values.astype(np.float32)

    docs: list[str] = []
    for _, row in df.iterrows():
        r = row.to_dict()
        if title_col == text_col:
            docs.append(build_document({"title": "", "text": str(row[text_col])}, "title", "text"))
        else:
            docs.append(build_document(r, title_col, text_col))

    X = np.array(docs, dtype=object)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    vocab_size = 20_000
    max_len = 400

    inputs = layers.Input(shape=(1,), dtype=tf.string)
    vectorize = layers.TextVectorization(
        max_tokens=vocab_size,
        output_mode="int",
        output_sequence_length=max_len,
        standardize="lower_and_strip_punctuation",
        split="whitespace",
    )
    vectorize.adapt(tf.data.Dataset.from_tensor_slices(X_train).batch(1024))

    x = vectorize(inputs)
    x = layers.Embedding(vocab_size + 1, 128, mask_zero=True)(x)
    x = layers.Bidirectional(layers.LSTM(64, dropout=0.2))(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    cb = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=[cb], verbose=1)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    keras_path = artifact_dir / "text_model_lstm.keras"
    model.save(keras_path)

    meta = {"data_path": str(data_path), "vocab_size": vocab_size, "max_len": max_len}
    (artifact_dir / "text_model_lstm.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved LSTM model to {keras_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()
    train(args.data, args.out_dir, epochs=args.epochs)


if __name__ == "__main__":
    main()
