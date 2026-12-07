"""
advanced_models.py - Production-grade model options beyond basic BERT.

Models available (best for email spam):
  1. distilbert    → 40% faster than BERT, 97% of its accuracy  ← RECOMMENDED start
  2. roberta       → Better on informal/noisy text (SMS-like)
  3. deberta       → Highest accuracy per parameter
  4. ensemble      → BiLSTM + DistilBERT voting (most robust)

Every model trains on config.DATA_PATH, the same corpus as src/trainer.py, in
PyTorch (transformers >= 5 has no TensorFlow models). Each saves to
outputs/models/<name>/ with a training_meta.json; run --compare for the
metrics measured on this machine.

Usage:
    python advanced_models.py --benchmark         # benchmark all models
    python advanced_models.py --train distilbert  # train specific model
    python advanced_models.py --train ensemble    # train ensemble
    python advanced_models.py --compare           # compare saved models
"""

import os
import sys
import json
import time
import argparse
import logging

# TensorFlow before pandas: on some Windows installs, loading pandas first
# makes TensorFlow's native DLL fail to initialise.
import tensorflow  # noqa: F401

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import config
from src.data_loader import load_dataset, split_dataset, compute_weights

log = logging.getLogger("advanced_models")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")

MODELS_DIR = Path(config.BASELINE_MODEL_PATH).parent
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ── Model Configs ─────────────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    name        : str
    hf_id       : str
    max_length  : int
    batch_size  : int
    learning_rate: float
    epochs      : int
    description : str

MODEL_CONFIGS = {
    "distilbert": ModelConfig(
        name          = "distilbert",
        hf_id         = "distilbert-base-uncased",
        max_length    = 128,
        batch_size    = 32,
        learning_rate = 3e-5,
        epochs        = 4,
        description   = "40% faster than BERT, 97% of accuracy. Best speed/accuracy trade-off."
    ),
    "roberta": ModelConfig(
        name          = "roberta",
        hf_id         = "roberta-base",
        max_length    = 128,
        batch_size    = 16,
        learning_rate = 2e-5,
        epochs        = 4,
        description   = "Better on informal/noisy text. Excellent for SMS-style spam."
    ),
    "deberta": ModelConfig(
        name          = "deberta",
        hf_id         = "microsoft/deberta-v3-small",
        max_length    = 128,
        batch_size    = 16,
        learning_rate = 1.5e-5,
        epochs        = 5,
        description   = "Highest accuracy per parameter. Best overall model."
    ),
    "distilbert-multilingual": ModelConfig(
        name          = "distilbert-multilingual",
        hf_id         = "distilbert-base-multilingual-cased",
        max_length    = 128,
        batch_size    = 32,
        learning_rate = 3e-5,
        epochs        = 4,
        description   = "Multilingual — use if your emails contain non-English text."
    ),
}


# ── Transformer Trainer ───────────────────────────────────────────────────────

class TransformerTrainer:
    """Train any HuggingFace transformer for spam detection."""

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    def train(
        self,
        train_df     : pd.DataFrame,
        val_df       : pd.DataFrame,
        test_df      : pd.DataFrame,
        class_weights: dict,
        save_path    : Optional[str] = None,
    ) -> dict:
        from src.trainer import fine_tune_transformer

        save_path = save_path or str(MODELS_DIR / self.cfg.name)

        log.info(f"Training {self.cfg.name} ({self.cfg.hf_id})...")
        log.info(f"  max_length={self.cfg.max_length}, batch={self.cfg.batch_size}, lr={self.cfg.learning_rate}")

        start = time.time()
        y_test, y_pred_prob = fine_tune_transformer(
            model_name=self.cfg.hf_id,
            save_path=save_path,
            splits=(train_df, val_df, test_df),
            max_length=self.cfg.max_length,
            batch_size=self.cfg.batch_size,
            learning_rate=self.cfg.learning_rate,
            epochs=self.cfg.epochs,
            patience=2,
            class_weights=class_weights,
        )
        train_time = time.time() - start

        y_pred  = (y_pred_prob > 0.5).astype(int)
        metrics = self._compute_metrics(y_test, y_pred, y_pred_prob)
        metrics["train_time_sec"] = round(train_time, 1)

        # Save metrics
        meta = {
            "model_name"  : self.cfg.name,
            "hf_id"       : self.cfg.hf_id,
            "metrics"     : metrics,
            "config"      : {
                "max_length"    : self.cfg.max_length,
                "batch_size"    : self.cfg.batch_size,
                "learning_rate" : self.cfg.learning_rate,
                "epochs"        : self.cfg.epochs,
            },
            "trained_at"  : pd.Timestamp.utcnow().isoformat(),
        }
        with open(Path(save_path) / "training_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        log.info(f"{self.cfg.name} trained in {train_time:.0f}s")
        log.info(f"  Accuracy={metrics['accuracy']:.4f}  F1={metrics['f1']:.4f}  AUC={metrics['auc']:.4f}")
        log.info(f"  Saved → {save_path}")

        return metrics

    def _compute_metrics(self, y_true, y_pred, y_pred_prob) -> dict:
        from sklearn.metrics import (
            accuracy_score, f1_score, precision_score,
            recall_score, roc_auc_score
        )
        return {
            "accuracy" : round(float(accuracy_score(y_true, y_pred)),        4),
            "f1"       : round(float(f1_score(y_true, y_pred)),              4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall"   : round(float(recall_score(y_true, y_pred)),          4),
            "auc"      : round(float(roc_auc_score(y_true, y_pred_prob)),    4),
        }

    def benchmark_inference(self, texts: list, n_runs: int = 100) -> dict:
        """Measure inference latency (ms per email)."""
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        save_path = str(MODELS_DIR / self.cfg.name)
        if not (Path(save_path) / "config.json").exists():
            return {"error": f"Model not trained yet: {save_path}"}

        tokenizer = AutoTokenizer.from_pretrained(save_path)
        model     = AutoModelForSequenceClassification.from_pretrained(save_path).eval()

        def run(batch):
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                            max_length=self.cfg.max_length)
            with torch.no_grad():
                model(**enc)

        run(texts[:1])   # warm up

        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            run(texts)
            times.append((time.perf_counter() - start) * 1000 / len(texts))

        return {
            "model"        : self.cfg.name,
            "avg_ms"       : round(np.mean(times), 2),
            "p50_ms"       : round(np.percentile(times, 50), 2),
            "p95_ms"       : round(np.percentile(times, 95), 2),
            "emails_per_sec": round(1000 / np.mean(times), 1),
        }


# ── Ensemble Model ────────────────────────────────────────────────────────────

class EnsemblePredictor:
    """
    Weighted ensemble: BiLSTM + DistilBERT.

    Final prediction = weighted average of both model probabilities.
    Weights default to 0.3 (BiLSTM) + 0.7 (DistilBERT).
    """

    def __init__(
        self,
        bilstm_weight     : float = 0.3,
        distilbert_weight : float = 0.7,
    ):
        self.bilstm_weight     = bilstm_weight
        self.distilbert_weight = distilbert_weight
        self._bilstm      = None
        self._distilbert  = None
        self._tokenizer   = None
        self._hf_tokenizer = None

    def load(self):
        from src.preprocessor import SpamTokenizer
        from src.models.baseline_model import load_baseline_model
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        log.info("Loading BiLSTM for ensemble...")
        self._tokenizer = SpamTokenizer.load()
        self._bilstm    = load_baseline_model()

        distilbert_path = str(MODELS_DIR / "distilbert")
        if not (Path(distilbert_path) / "config.json").exists():
            raise FileNotFoundError(
                f"DistilBERT not found at {distilbert_path}. "
                f"Run: python advanced_models.py --train distilbert"
            )
        log.info("Loading DistilBERT for ensemble...")
        self._hf_tokenizer = AutoTokenizer.from_pretrained(distilbert_path)
        self._distilbert   = AutoModelForSequenceClassification.from_pretrained(distilbert_path).eval()
        log.info("Ensemble loaded.")

    def predict_proba(self, texts: list) -> np.ndarray:
        """Returns spam probabilities for a list of texts."""
        # BiLSTM
        encoded    = self._tokenizer.encode(texts)
        bilstm_prob = self._bilstm.predict(encoded, verbose=0).flatten()

        # DistilBERT, in chunks: evaluate() passes the whole test split at once
        import torch
        chunks = []
        for i in range(0, len(texts), 32):
            enc = self._hf_tokenizer(
                texts[i:i + 32], return_tensors="pt", padding=True,
                truncation=True, max_length=MODEL_CONFIGS["distilbert"].max_length
            )
            with torch.no_grad():
                logits = self._distilbert(**enc).logits
            chunks.append(torch.softmax(logits, dim=-1)[:, 1].numpy())
        distilbert_prob = np.concatenate(chunks)

        # Weighted average
        ensemble_prob = (
            self.bilstm_weight * bilstm_prob +
            self.distilbert_weight * distilbert_prob
        )
        return ensemble_prob

    def predict(self, text: str, threshold: float = 0.5) -> dict:
        probs = self.predict_proba([text])
        spam_prob = float(probs[0])
        label = "SPAM" if spam_prob >= threshold else "HAM"
        return {
            "label"    : label,
            "spam_prob": round(spam_prob, 4),
            "ham_prob" : round(1 - spam_prob, 4),
            "confidence": round(spam_prob if label == "SPAM" else 1 - spam_prob, 4),
            "model"    : "ensemble",
        }

    def evaluate(self, test_df: pd.DataFrame) -> dict:
        from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

        probs  = self.predict_proba(test_df["text"].tolist())
        preds  = (probs > 0.5).astype(int)
        y_true = test_df["label"].values

        return {
            "accuracy": round(float(accuracy_score(y_true, preds)), 4),
            "f1"      : round(float(f1_score(y_true, preds)),       4),
            "auc"     : round(float(roc_auc_score(y_true, probs)),  4),
            "model"   : "ensemble",
        }


# ── Benchmark & Compare ───────────────────────────────────────────────────────

def compare_saved_models() -> pd.DataFrame:
    """Load training_meta.json from all saved models and compare."""
    rows = []
    for model_dir in MODELS_DIR.iterdir():
        if not model_dir.is_dir():
            continue
        meta_path = model_dir / "training_meta.json"
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            row = {"model": meta["model_name"], **meta.get("metrics", {})}
            rows.append(row)

    if not rows:
        print("No trained models found. Train at least one model first.")
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    print(f"\n{'='*70}")
    print(f"  MODEL COMPARISON (sorted by F1)")
    print(f"{'='*70}")
    print(df.to_string(index=False))
    print(f"{'='*70}\n")
    return df


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Advanced spam detection models")
    parser.add_argument("--train",     choices=list(MODEL_CONFIGS.keys()) + ["ensemble"],
                        help="Train a specific model")
    parser.add_argument("--compare",   action="store_true", help="Compare all trained models")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark inference speed")
    parser.add_argument("--list",      action="store_true", help="List available models")
    args = parser.parse_args()

    if args.list:
        print(f"\n{'─'*60}")
        print(f"  Available Models")
        print(f"{'─'*60}")
        for name, cfg in MODEL_CONFIGS.items():
            print(f"  {name:<30} {cfg.description}")
        print(f"{'─'*60}\n")

    if args.compare:
        compare_saved_models()

    if args.train:
        # Same corpus as src/trainer.py (config.DATA_PATH), so --compare is
        # comparing models and not datasets.
        train_df, val_df, test_df = split_dataset(load_dataset())
        class_weights = compute_weights(train_df["label"].values)

        if args.train == "ensemble":
            log.info("Training ensemble requires BiLSTM (already trained) + DistilBERT.")
            log.info("Training DistilBERT component...")
            cfg     = MODEL_CONFIGS["distilbert"]
            trainer = TransformerTrainer(cfg)
            metrics = trainer.train(train_df, val_df, test_df, class_weights)
            log.info("DistilBERT trained. Evaluating ensemble...")
            ensemble = EnsemblePredictor()
            ensemble.load()
            ens_metrics = ensemble.evaluate(test_df)
            print(f"\nEnsemble metrics: {ens_metrics}")
        else:
            cfg     = MODEL_CONFIGS[args.train]
            trainer = TransformerTrainer(cfg)
            metrics = trainer.train(train_df, val_df, test_df, class_weights)

        print(f"\nFinal metrics for {args.train}:")
        print(json.dumps(metrics, indent=2))

    if args.benchmark:
        sample_texts = [
            "FREE ENTRY! Win a prize now!!!",
            "Hi, see you at the meeting tomorrow",
            "URGENT: Verify your account immediately",
            "Can you review this document?",
        ]
        print(f"\n{'─'*50}")
        print(f"  Inference Benchmark")
        print(f"{'─'*50}")
        for name, cfg in MODEL_CONFIGS.items():
            trainer = TransformerTrainer(cfg)
            result  = trainer.benchmark_inference(sample_texts)
            if "error" not in result:
                print(f"  {name:<30} {result['avg_ms']:>6.1f}ms avg  {result['emails_per_sec']:>5.0f} emails/sec")
        print(f"{'─'*50}\n")
