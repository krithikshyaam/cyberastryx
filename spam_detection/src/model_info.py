"""
model_info.py - What is known about a trained model: its artifact, its test
metrics, and the corpus it was trained on. Read by the API's /v1/model.

Metrics are stored next to a fingerprint of the model file they were measured
on. Retraining replaces the model file, so a metrics file left over from an
earlier model stops matching and is not reported for the new one.
"""

import hashlib
import json
import os
from datetime import datetime, timezone

from src import config

ARCHITECTURES = {
    "baseline": "BiLSTM",
    "transformer": "BERT (fine-tuned)",
}


def artifact_path(model_type: str):
    """The weights file for a model type, or None if it has not been trained."""
    if model_type == "baseline":
        path = os.path.join(config.BASELINE_MODEL_PATH, "best_model.keras")
        return path if os.path.exists(path) else None
    for name in ("model.safetensors", "pytorch_model.bin"):
        path = os.path.join(config.TRANSFORMER_MODEL_PATH, name)
        if os.path.exists(path):
            return path
    return None


_fingerprint_cache = {}


def fingerprint(path: str) -> str:
    # Hashing a BERT checkpoint takes over a second, and /v1/model is polled
    # by the dashboard, so remember the answer until the file changes.
    stat = os.stat(path)
    key = (path, stat.st_mtime_ns, stat.st_size)
    if key not in _fingerprint_cache:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        _fingerprint_cache.clear()
        _fingerprint_cache[key] = digest.hexdigest()
    return _fingerprint_cache[key]


def metrics_path(model_type: str) -> str:
    return os.path.join(config.REPORTS_DIR, f"{model_type}_metrics.json")


def save_metrics(model_type: str, y_true, y_pred_prob, threshold: float = 0.5) -> dict:
    """Score test-split predictions and store them against the current model file."""
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
    )

    y_pred = (y_pred_prob > threshold).astype(int)
    path = artifact_path(model_type)
    record = {
        "model_type"  : model_type,
        "fingerprint" : fingerprint(path) if path else None,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "test_samples": int(len(y_true)),
        "accuracy"    : round(float(accuracy_score(y_true, y_pred)), 4),
        "precision"   : round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall"      : round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1"          : round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "auc"         : round(float(roc_auc_score(y_true, y_pred_prob)), 4),
    }
    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    with open(metrics_path(model_type), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    return record


def load_metrics(model_type: str, current_fingerprint: str):
    """Metrics for the model file that is on disk now, or None."""
    try:
        with open(metrics_path(model_type), encoding="utf-8") as f:
            record = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if not current_fingerprint or record.get("fingerprint") != current_fingerprint:
        return None
    return record


_dataset_cache = {}


def dataset_summary() -> dict:
    """Size and class balance of config.DATA_PATH. Cached; None counts if unreadable."""
    path = config.DATA_PATH
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return {"file": os.path.basename(path), "total": None, "spam": None, "ham": None}
    cached = _dataset_cache.get(path)
    if cached and cached[0] == mtime:
        return cached[1]

    summary = {"file": os.path.basename(path), "total": None, "spam": None, "ham": None}
    try:
        import pandas as pd
        if path.endswith(".parquet"):
            labels = pd.read_parquet(path, columns=["label"])["label"]
        else:
            labels = pd.read_csv(path, usecols=["label"], encoding=config.ENCODING)["label"]
        labels = labels.dropna().astype(int)
        summary.update(total=int(len(labels)), spam=int(labels.sum()), ham=int((labels == 0).sum()))
    except Exception:
        pass   # e.g. pyarrow missing: report the file, leave the counts unknown
    _dataset_cache[path] = (mtime, summary)
    return summary


def describe(model_type: str) -> dict:
    path = artifact_path(model_type)
    fp = fingerprint(path) if path else None
    return {
        "model_type"  : model_type,
        "architecture": ARCHITECTURES.get(model_type, model_type),
        "trained"     : path is not None,
        "file_modified_at": (
            datetime.fromtimestamp(os.path.getmtime(path), timezone.utc).isoformat() if path else None
        ),
        "fingerprint" : fp[:12] if fp else None,
        "metrics"     : load_metrics(model_type, fp),
        "dataset"     : dataset_summary(),
        "max_sequence_length": (
            config.MAX_SEQ_LEN if model_type == "baseline" else config.TRANSFORMER["max_length"]
        ),
    }
