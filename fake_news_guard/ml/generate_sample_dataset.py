"""
Generate a tiny labeled CSV so you can train and run the API without Kaggle first.

For real accuracy, replace with a full dataset:
  https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

Usage:
  python -m ml.generate_sample_dataset --out ml/data/sample_fake_news.csv --rows 400
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

REAL_SNIPPETS = [
    "The city council approved the budget after a six-hour session on Tuesday.",
    "Inflation data released today showed a modest decline in core prices.",
    "Scientists published peer-reviewed findings on vaccine efficacy in The Lancet.",
    "The national weather service issued a flood watch for three counties.",
    "The central bank held interest rates steady, citing labor market stability.",
]

FAKE_SNIPPETS = [
    "SHOCKING: Doctors HATE this one trick — cures all disease overnight!!!",
    "You won't believe what celebrities did on the moon last week (EXPOSED).",
    "Government admits birds are not real — leaked memo goes viral.",
    "Aliens landed in Ohio; FBI says 'nothing to see here' as usual.",
    "Secret society controls all media; this article is the only truth left.",
]


def generate(rows: int, seed: int) -> pd.DataFrame:
    random.seed(seed)
    data = []
    for i in range(rows):
        is_fake = random.random() < 0.5
        pool = FAKE_SNIPPETS if is_fake else REAL_SNIPPETS
        text = random.choice(pool) + " " + random.choice(pool)
        title = random.choice(pool)[:80]
        data.append({"title": title, "text": text, "label": "FAKE" if is_fake else "REAL"})
    return pd.DataFrame(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("ml/data/sample_fake_news.csv"))
    ap.add_argument("--rows", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = generate(args.rows, args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
