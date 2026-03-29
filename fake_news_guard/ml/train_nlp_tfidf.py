"""
Train a calibrated TF-IDF + linear model for fake vs real news.

Designed for Kaggle-style CSVs (e.g. Fake and Real News, ISOT merged corpus).
Column names are auto-detected with sensible fallbacks.

Dataset (example):
  https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

Usage:
  python -m ml.train_nlp_tfidf --data ml/data/WELFake_Dataset.csv --out artifacts/text_model_tfidf.joblib
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ml.preprocess import build_document


def _detect_columns(df: pd.DataFrame) -> tuple[str, str, str]:
    """Map common dataset schemas to (title_col, text_col, label_col)."""
    cols = {c.lower(): c for c in df.columns}
    # Label
    for candidate in ("label", "labels", "target", "class", "is_fake", "isfake"):
        if candidate in cols:
            label_col = cols[candidate]
            break
    else:
        for c in df.columns:
            if df[c].dtype == object and df[c].str.lower().isin(["fake", "real"]).any():
                label_col = c
                break
        else:
            raise ValueError(f"Could not detect label column. Columns: {list(df.columns)}")

    title_col = next((cols[k] for k in ("title", "headline") if k in cols), None)
    text_col = next((cols[k] for k in ("text", "article", "body", "news") if k in cols), None)
    if text_col is None:
        # Single text column
        lone = [c for c in df.columns if c != label_col]
        if len(lone) == 1:
            text_col = lone[0]
            title_col = None
        else:
            raise ValueError(f"Could not detect text column. Columns: {list(df.columns)}")
    return title_col or text_col, text_col, label_col


def _normalize_labels(series: pd.Series) -> pd.Series:
    """Map labels to 0 = REAL, 1 = FAKE."""
    s = series.astype(str).str.lower().str.strip()
    if s.isin(["0", "1"]).all():
        return s.astype(int)
    mapping = {
        "real": 0,
        "true": 0,
        "genuine": 0,
        "fake": 1,
        "false": 1,
        "satire": 1,
    }
    out = s.map(mapping)
    if out.isna().any():
        unknown = s[out.isna()].unique()[:10]
        raise ValueError(f"Unknown label values: {unknown}")
    return out.astype(int)


def train(data_path: Path, out_path: Path, test_size: float = 0.15, random_state: int = 42) -> None:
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

    X_train, X_test, y_train, y_test = train_test_split(
        docs, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Sublinear TF + word + char n-grams: strong baseline without BERT-sized compute.
    # min_df=1 keeps small demo CSVs working; use min_df=2+ on full Kaggle corpora.
    vectorizer = TfidfVectorizer(
        max_features=80_000,
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    base_clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="saga",
        random_state=random_state,
    )
    # Calibrate probabilities for trustworthy confidence percentages in the API.
    calibrated = CalibratedClassifierCV(base_clf, method="sigmoid", cv=3)
    pipe = Pipeline([("tfidf", vectorizer), ("clf", calibrated)])
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y_test, proba)
    report = classification_report(y_test, preds, target_names=["REAL", "FAKE"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_path)

    meta = {
        "data_path": str(data_path),
        "n_samples": len(df),
        "roc_auc": float(auc),
        "test_size": test_size,
        "columns": {"title": title_col, "text": text_col, "label": label_col},
    }
    (out_path.parent / "text_model_tfidf.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(report)
    print(f"ROC-AUC: {auc:.4f}")
    print(f"Saved model to {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Train TF-IDF + calibrated logistic regression.")
    p.add_argument("--data", type=Path, required=True, help="Path to CSV dataset")
    p.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/text_model_tfidf.joblib"),
        help="Output joblib path",
    )
    p.add_argument("--test-size", type=float, default=0.15)
    args = p.parse_args()
    train(args.data, args.out, test_size=args.test_size)


if __name__ == "__main__":
    main()
