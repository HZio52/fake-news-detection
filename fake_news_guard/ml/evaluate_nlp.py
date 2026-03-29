"""
Evaluate a saved TF-IDF joblib model on a held-out CSV (same schema as training).

Usage:
  python -m ml.evaluate_nlp --model artifacts/text_model_tfidf.joblib --data ml/data/test_slice.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score

from ml.preprocess import build_document
from ml.train_nlp_tfidf import _detect_columns, _normalize_labels


def evaluate(model_path: Path, data_path: Path) -> None:
    pipe = joblib.load(model_path)
    df = pd.read_csv(data_path)
    title_col, text_col, label_col = _detect_columns(df)
    y = _normalize_labels(df[label_col])
    docs = []
    for _, row in df.iterrows():
        r = row.to_dict()
        if title_col == text_col:
            docs.append(build_document({"title": "", "text": str(row[text_col])}, "title", "text"))
        else:
            docs.append(build_document(r, title_col, text_col))
    proba = pipe.predict_proba(docs)[:, 1]
    preds = (proba >= 0.5).astype(int)
    print(classification_report(y, preds, target_names=["REAL", "FAKE"]))
    print(f"ROC-AUC: {roc_auc_score(y, proba):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()
    evaluate(args.model, args.data)


if __name__ == "__main__":
    main()
