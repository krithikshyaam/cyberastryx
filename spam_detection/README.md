# Email Spam Detection - LLM Pipeline

A two-stage email spam detection system built with TensorFlow/Keras.

## Project Structure

```
spam_detection/
├── README.md
├── requirements.txt
├── data/
│   └── processed_data_clean.parquet ← training corpus (58,868 emails)
├── src/
│   ├── config.py               ← All hyperparameters & paths
│   ├── data_loader.py          ← Load & preprocess your dataset
│   ├── preprocessor.py         ← Text cleaning & tokenization
│   ├── models/
│   │   ├── baseline_model.py   ← Stage 1: BiLSTM baseline
│   │   └── transformer_model.py← Stage 2: Fine-tuned BERT
│   ├── trainer.py              ← Training loop with callbacks
│   ├── evaluator.py            ← Metrics, confusion matrix, report
│   └── predict.py              ← Inference on new emails
├── notebooks/
│   └── exploration.ipynb       ← EDA notebook
└── outputs/
    ├── models/                 ← Saved model weights
    └── reports/                ← Evaluation reports & plots
```

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Dataset
Training reads `config.DATA_PATH`, which points at
`data/processed_data_clean.parquet`: 58,868 Enron/TREC emails, ~58.6% spam.
To train on something else, point `DATA_PATH` at your own CSV or parquet file.

### 3. Run Stage 1 — Baseline (BiLSTM)
Run everything from `spam_detection/` as a module (`python -m ...`); the code
imports `src.*`, so `python src/trainer.py` fails with `No module named 'src'`.
```bash
python -m src.trainer --model baseline
```

### 4. Run Stage 2 — Transformer (BERT fine-tuning)
```bash
python -m src.trainer --model transformer
```

### 5. Predict on new emails
```bash
python -m src.predict --model baseline --text "Congratulations! You've won $1000!"
python -m src.predict --model transformer --text "Hi, can we schedule a call tomorrow?"
```

## Dataset Format

`src/data_loader.py` accepts any of these column layouts (0 = ham, 1 = spam):
- `full_text` + `label` (the shipped parquet)
- `text` + `label` (e.g. `data/unified_dataset.csv` from `dataset_pipeline.py --merge`)
- `config.TEXT_COL` + `config.LABEL_COL`, where string labels such as `ham`/`spam` are mapped to 0/1

## Model Stages

| Stage | Model | Accuracy (typical) | Training Time |
|-------|-------|--------------------|---------------|
| 1 | BiLSTM + Embeddings | ~97% | ~5 min |
| 2 | BERT fine-tuned | ~99%+ | ~30 min |

## GPU Usage
Both models auto-detect GPU. BERT fine-tuning strongly benefits from GPU.
