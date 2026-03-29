# Fake News Guard

Production-style fake news detection: **NLP** (TF-IDF + calibrated logistic regression, optional **BiLSTM**), **OCR** (Tesseract), optional **CNN** artifact scorer, **FastAPI** backend, and a **vanilla HTML/CSS/JS** UI.

## Dataset (Kaggle)

- **Fake and real news** (two CSVs: `Fake.csv`, `True.csv`): [clmentbisaillon/fake-and-real-news-dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
- Merge into one CSV with columns `title`, `text`, `label` (`FAKE` / `REAL`), or use any CSV the trainer can auto-detect (see `ml/train_nlp_tfidf.py`).

## Project layout

```
fake_news_guard/
├── app/
│   ├── main.py                 # FastAPI app + static UI route
│   ├── config.py               # Settings / paths
│   ├── api/v1/
│   │   ├── routes.py           # JSON endpoints
│   │   └── schemas.py          # Pydantic models
│   ├── core/
│   │   └── model_registry.py   # Lazy load TF-IDF or Keras LSTM + optional CNN
│   └── services/
│       ├── document_parser.py  # PDF / DOCX / TXT / image sniffing
│       ├── ocr_service.py      # pytesseract wrapper
│       └── prediction_service.py
├── ml/
│   ├── preprocess.py
│   ├── train_nlp_tfidf.py      # Primary trainer (scikit-learn)
│   ├── train_nlp_lstm.py       # Optional BiLSTM (needs TensorFlow)
│   ├── train_cnn_manipulation.py
│   ├── evaluate_nlp.py
│   └── generate_sample_dataset.py
├── artifacts/                  # Trained models (gitignored — create locally)
├── static/                     # CSS + JS
├── templates/index.html        # UI shell
├── tests/
├── requirements.txt
├── requirements-tensorflow.txt # LSTM / CNN only
└── run.py
```

## Quick start (local)

1. **Python 3.10+**, create a venv and install deps:

   ```powershell
   cd "path\to\fake_news_guard"
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Tesseract** (for OCR): install from [UB Mannheim builds](https://github.com/UB-Mannheim/tesseract/wiki) and either add to `PATH` or set `TESSERACT_CMD` in `.env` (see `.env.example`).

3. **Train the text model** (small sample so the API works immediately):

   ```powershell
   python -m ml.generate_sample_dataset --out ml/data/sample_fake_news.csv --rows 500
   python -m ml.train_nlp_tfidf --data ml/data/sample_fake_news.csv --out artifacts/text_model_tfidf.joblib
   ```

4. **Run the API + UI**:

   ```powershell
   python run.py
   ```

   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) — API docs at `/docs`.

5. **Optional — LSTM** (install TensorFlow):

   ```powershell
   pip install -r requirements-tensorflow.txt
   python -m ml.train_nlp_lstm --data ml/data/your_merged.csv
   ```

   Set `TEXT_BACKEND=lstm` in `.env` to prefer `artifacts/text_model_lstm.keras`.

6. **Optional — manipulation CNN** (synthetic proxy; replace data for production):

   ```powershell
   pip install -r requirements-tensorflow.txt
   python -m ml.train_cnn_manipulation --out artifacts/manipulation_cnn.keras
   ```

## API

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/predict/text` | JSON `{ "text", "title?" }` |
| POST | `/api/v1/predict/image` | multipart `file` |
| POST | `/api/v1/predict/file` | PDF / DOCX / TXT / image |
| GET | `/api/v1/health` | Liveness |

Response: `label` (`REAL` \| `FAKE`), `confidence` (%), `prob_fake`, `source`, `detail`.

## Tests

```powershell
pytest
```

## Evaluate a saved TF-IDF model

```powershell
python -m ml.evaluate_nlp --model artifacts/text_model_tfidf.joblib --data ml/data/holdout.csv
```
