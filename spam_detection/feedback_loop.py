"""
feedback_loop.py - Active learning feedback loop for continuous model improvement.

How it works:
  1. Your n8n workflow labels emails (SPAM or HAM)
  2. When you correct a wrong prediction, n8n calls POST /feedback
  3. Corrections are stored in data/feedback_store.jsonl
  4. Once enough accumulate, POST /feedback/retrain (or the CLI, or a cron
     job) retrains on the full corpus plus every correction so far
  5. A retrain started through the API hot-swaps the served model when it
     finishes; after a CLI retrain, restart api_server.py

n8n Integration:
  Add an HTTP Request node after your "If" node that calls:
    POST http://YOUR_SERVER:8000/feedback
    Authorization: Bearer <your API key>
    {
      "text"           : "{{ $json.emailText }}",
      "correct_label"  : "HAM",          ← what it actually was
      "predicted_label": "SPAM",          ← what your model said
      "email_id"       : "{{ $json.id }}"
    }

Usage:
    python feedback_loop.py --status          # show pending feedback
    python feedback_loop.py --retrain         # retrain if the thresholds are met
    python feedback_loop.py --retrain --force # retrain now regardless
    python feedback_loop.py --retrain --min 10  # retrain if >= 10 samples
    python feedback_loop.py --import-csv labelled.csv  # load labelled mail
"""

import os
import sys
import json
import time
import argparse
import hashlib
import logging
import threading
from datetime import datetime
from pathlib import Path

# TensorFlow before pandas: on some Windows installs, loading pandas first
# makes TensorFlow's native DLL fail to initialise.
import tensorflow  # noqa: F401

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import config
from src.quality_gate import QualityGateRejected, holdout_prefixes
from state_paths import state_path
import event_log

log = logging.getLogger("feedback")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR        = Path(__file__).resolve().parent / "data"
FEEDBACK_STORE  = Path(state_path(DATA_DIR / "feedback_store.jsonl"))    # raw corrections
RETRAIN_LOG     = Path(state_path(DATA_DIR / "retrain_history.json"))    # history of retrains
AUGMENTED_CSV   = Path(state_path(DATA_DIR / "augmented_dataset.csv"))   # base + feedback merged

FEEDBACK_STORE.parent.mkdir(parents=True, exist_ok=True)

# The API appends from FastAPI's threadpool while mark_used rewrites the file.
_store_lock = threading.Lock()


# ── Feedback Store ────────────────────────────────────────────────────────────

class FeedbackStore:
    """Append-only JSONL store for user corrections."""

    def __init__(self, path: Path = FEEDBACK_STORE):
        self.path = path

    def add(
        self,
        text         : str,
        correct_label: int,    # 0=ham, 1=spam
        predicted_label: int,  # what the model said
        email_id     : str = "",
        confidence   : float = 0.0,
        source       : str = "n8n",
    ) -> dict:
        """Record a correction. Returns the stored record."""
        record = {
            "id"              : hashlib.md5(text.encode()).hexdigest()[:12],
            "email_id"        : email_id,
            "text"            : text[:2000],
            "correct_label"   : int(correct_label),
            "predicted_label" : int(predicted_label),
            "was_wrong"       : correct_label != predicted_label,
            "confidence"      : float(confidence),
            "source"          : source,
            "timestamp"       : datetime.utcnow().isoformat() + "Z",
            "used_in_retrain" : False,
        }
        with _store_lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        log.info(
            f"Feedback stored: email={email_id[:8]} "
            f"correct={correct_label} predicted={predicted_label} "
            f"wrong={record['was_wrong']}"
        )
        return record

    def load_all(self) -> list:
        if not self.path.exists():
            return []
        records = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        return records

    def load_pending(self) -> list:
        """Load corrections not yet used in retraining."""
        return [r for r in self.load_all() if not r.get("used_in_retrain")]

    def load_wrong_predictions(self) -> list:
        """Load only misclassified emails (most valuable for retraining)."""
        return [r for r in self.load_all() if r.get("was_wrong")]

    def mark_used(self, ids: list):
        """Mark records as used in retraining."""
        with _store_lock:
            all_records = self.load_all()
            id_set = set(ids)
            for r in all_records:
                if r["id"] in id_set:
                    r["used_in_retrain"] = True
            with open(self.path, "w", encoding="utf-8") as f:
                for r in all_records:
                    f.write(json.dumps(r) + "\n")

    def get_stats(self) -> dict:
        records = self.load_all()
        if not records:
            return {"total": 0}
        df = pd.DataFrame(records)
        return {
            "total"          : len(df),
            "pending"        : int((~df["used_in_retrain"]).sum()),
            "wrong_only"     : int(df["was_wrong"].sum()),
            "false_positives": int(((df.predicted_label==1) & (df.correct_label==0)).sum()),
            "false_negatives": int(((df.predicted_label==0) & (df.correct_label==1)).sum()),
            "by_source"      : df.groupby("source").size().to_dict(),
            "since"          : df["timestamp"].min(),
            "latest"         : df["timestamp"].max(),
        }


# ── Dataset Augmentation ──────────────────────────────────────────────────────

class DatasetAugmenter:
    """
    Merges the training corpus with feedback corrections.

    A correction overrides any identical text in the corpus. Wrong predictions
    are upsampled in the training split only: upsampling before the split would
    put copies of the same email in both train and test and inflate the metrics.
    """

    def __init__(self, base_path: str = None):
        # The same corpus trainer.py uses, so a retrain never quietly swaps the
        # served model onto a different (or much smaller) dataset.
        self.base_path = base_path or config.DATA_PATH

    def build_splits(
        self,
        feedback_records: list,
        output_path     : Path = AUGMENTED_CSV,
        wrong_upsample  : int = 3,
    ):
        """
        Returns ((train_df, val_df, test_df), augmented_size).

        Args:
            feedback_records: every record in the FeedbackStore — not just the
                              pending ones, or the next retrain would forget
                              the corrections the previous one learned from
            output_path     : where to save base + corrections, for inspection
            wrong_upsample  : total copies of each wrong prediction in train
        """
        from src.data_loader import load_dataset, split_dataset

        base = load_dataset(self.base_path)[["text", "label"]].copy()
        base["source"]    = "base"
        base["was_wrong"] = False

        # Labelling the inbox can reach the emails the quality gate judges by.
        holdout = holdout_prefixes()
        usable = [r for r in feedback_records if not r["text"].startswith(holdout)]
        if len(usable) < len(feedback_records):
            log.info(f"Left {len(feedback_records) - len(usable)} corrections out: they are quality-gate test emails")
        feedback_records = usable

        if feedback_records:
            fb = pd.DataFrame(feedback_records).rename(columns={"correct_label": "label"})
            fb = fb.drop_duplicates(subset=["text"], keep="last")   # latest correction wins
            fb = fb[["text", "label", "was_wrong"]].assign(source="feedback")
            base = base[~base["text"].isin(fb["text"])]
            augmented = pd.concat([base, fb], ignore_index=True)
        else:
            augmented = base
        augmented["was_wrong"] = augmented["was_wrong"].astype(bool)

        augmented[["text", "label", "source"]].to_csv(output_path, index=False)
        log.info(
            f"Augmented dataset: {len(augmented):,} samples "
            f"({len(feedback_records)} feedback) -> saved to {output_path}"
        )

        train_df, val_df, test_df = split_dataset(augmented)

        wrong = train_df[train_df["was_wrong"]]
        if len(wrong) and wrong_upsample > 1:
            train_df = pd.concat([train_df] + [wrong] * (wrong_upsample - 1), ignore_index=True)
            train_df = train_df.sample(frac=1, random_state=config.RANDOM_SEED)
            log.info(f"Upsampled {len(wrong)} wrong predictions x{wrong_upsample} in train split")

        return (train_df, val_df, test_df), len(augmented)


# ── Bulk import ───────────────────────────────────────────────────────────────

def import_csv(path: str, predict=None) -> dict:
    """
    Load a labelled file into the corrections, for the next retrain.

    Columns: subject, from, snippet, true_label (as emails.csv), or text, label.
    Labels are 0 = legitimate, 1 = spam. Each row is scored by the served model,
    so a wrong prediction counts as one. Rows already stored, rows without text
    and the quality gate's own test emails are skipped.

    predict: replaces the served model's predict_batch (for tests).
    """
    from evaluate_classifier_api import build_email_text

    df = pd.read_csv(path, keep_default_na=False)
    if {"subject", "from", "snippet", "true_label"} <= set(df.columns):
        texts, labels = df.apply(build_email_text, axis=1).tolist(), df["true_label"].tolist()
    elif {"text", "label"} <= set(df.columns):
        texts, labels = df["text"].astype(str).tolist(), df["label"].tolist()
    else:
        raise ValueError("The CSV needs subject, from, snippet and true_label columns, or text and label.")

    bad = [i + 2 for i, label in enumerate(labels) if str(label).strip() not in ("0", "1")]
    if bad:
        raise ValueError(f"Labels must be 0 or 1. Check line(s) {bad[:10]}.")

    store = FeedbackStore()
    known = {r["id"] for r in store.load_all()}
    holdout = holdout_prefixes()
    counts = {"imported": 0, "wrong": 0, "duplicates": 0, "gate_test_emails": 0, "empty": 0}
    rows = []
    for text, label in zip(texts, labels):
        if not text.strip():
            counts["empty"] += 1
        elif text.startswith(holdout):
            counts["gate_test_emails"] += 1
        elif hashlib.md5(text.encode()).hexdigest()[:12] in known:
            counts["duplicates"] += 1
        else:
            known.add(hashlib.md5(text.encode()).hexdigest()[:12])
            rows.append((text, int(label)))

    if rows:
        if predict is None:
            from src.predict import SpamPredictor
            predict = SpamPredictor("baseline").predict_batch
        for (text, label), result in zip(rows, predict([t for t, _ in rows])):
            predicted = 1 if result["label"] == "SPAM" else 0
            store.add(text, label, predicted, confidence=result["confidence"], source="import")
            counts["imported"] += 1
            counts["wrong"] += int(predicted != label)
    return counts


# ── Retraining Manager ────────────────────────────────────────────────────────

class RetrainManager:
    """
    Orchestrates automatic retraining when enough feedback accumulates.

    Threshold-based trigger:
      - MIN_WRONG_TO_RETRAIN  : retrain when N wrong predictions accumulate
      - MIN_TOTAL_TO_RETRAIN  : or when N total feedback items accumulate
    """

    MIN_WRONG_TO_RETRAIN = 20    # retrain after 20 wrong predictions
    MIN_TOTAL_TO_RETRAIN = 50    # or 50 total feedback items

    def __init__(self):
        self.store    = FeedbackStore()
        self.augmenter = DatasetAugmenter()

    def should_retrain(self) -> tuple[bool, str]:
        """Returns (should_retrain, reason)."""
        pending = self.store.load_pending()
        wrong   = [r for r in pending if r.get("was_wrong")]

        if len(wrong) >= self.MIN_WRONG_TO_RETRAIN:
            return True, f"{len(wrong)} wrong predictions accumulated"
        if len(pending) >= self.MIN_TOTAL_TO_RETRAIN:
            return True, f"{len(pending)} pending feedback items accumulated"
        return False, f"Only {len(wrong)} wrong / {len(pending)} pending (thresholds: {self.MIN_WRONG_TO_RETRAIN}/{self.MIN_TOTAL_TO_RETRAIN})"

    def retrain(
        self,
        model_type    : str = "baseline",
        force         : bool = False,
        min_samples   : int = 0,
    ) -> dict:
        """
        Run retraining pipeline. Overwrites the saved model for model_type.

        Args:
            model_type  : "baseline" or "transformer"
            force       : Skip threshold check
            min_samples : Only retrain if at least this many feedback samples

        Returns:
            dict with status, metrics, timing
        """
        result = {
            "status"    : "skipped",
            "timestamp" : datetime.utcnow().isoformat() + "Z",
            "model_type": model_type,
        }

        # Check threshold
        if not force:
            should, reason = self.should_retrain()
            if not should:
                log.info(f"Skipping retrain: {reason}")
                result["reason"] = reason
                return result

        pending = self.store.load_pending()
        if len(pending) < min_samples:
            log.info(f"Not enough samples: {len(pending)} < {min_samples}")
            result["reason"] = f"Not enough samples ({len(pending)} < {min_samples})"
            return result

        log.info(f"Starting retrain with {len(pending)} new feedback samples...")
        start = time.time()

        try:
            from src import trainer

            splits, dataset_size = self.augmenter.build_splits(self.store.load_all())
            # Without the modern mail a retrain would forget it, and the
            # quality gate would refuse the result.
            import modern_data
            splits, held = modern_data.extend(splits)
            if held is not None:
                log.info(f"Added the modern mail in {modern_data.MODERN_DIR} ({len(splits[0]):,} training rows)")

            if model_type == "baseline":
                y_test, y_pred_prob = trainer.train_baseline(splits)
            else:
                y_test, y_pred_prob = trainer.train_transformer(splits)
            y_pred = (y_pred_prob > 0.5).astype(int)
            metrics = self._compute_metrics(y_test, y_pred, y_pred_prob)

            self.store.mark_used([r["id"] for r in pending])

            elapsed = time.time() - start
            result.update({
                "status"        : "success",
                "samples_used"  : len(pending),
                "dataset_size"  : dataset_size,
                "metrics"       : metrics,
                "elapsed_sec"   : round(elapsed, 1),
            })
            log.info(f"Retrain complete in {elapsed:.0f}s — metrics: {metrics}")

        except QualityGateRejected as e:
            # Corrections stay pending: they were not learned by a served model.
            result["status"] = "rejected"
            result["reason"] = str(e)
            log.warning(f"Retrain rejected by the quality gate: {e}")

        except Exception as e:
            result["status"] = "failed"
            result["error"]  = str(e)
            log.exception(f"Retrain failed: {e}")

        self._log_retrain(result)
        return result

    def _compute_metrics(self, y_true, y_pred, y_pred_prob) -> dict:
        from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, accuracy_score
        return {
            "accuracy" : round(float(accuracy_score(y_true, y_pred)),  4),
            "f1"       : round(float(f1_score(y_true, y_pred)),        4),
            "precision": round(float(precision_score(y_true, y_pred)), 4),
            "recall"   : round(float(recall_score(y_true, y_pred)),    4),
            "auc"      : round(float(roc_auc_score(y_true, y_pred_prob)), 4),
        }

    def _log_retrain(self, result: dict):
        status = result["status"]
        if status == "success":
            m = result.get("metrics", {})
            event_log.record("INFO", "retrain", f"Retrain finished: {result['model_type']}, test accuracy {m.get('accuracy')}")
        else:
            level = "WARN" if status == "rejected" else "ERROR"
            event_log.record(level, "retrain", f"Retrain {status}: {result.get('error') or result.get('reason', '')}")
        history = []
        if RETRAIN_LOG.exists():
            with open(RETRAIN_LOG, encoding="utf-8") as f:
                history = json.load(f)
        history.append(result)
        with open(RETRAIN_LOG, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    def get_history(self) -> list:
        if not RETRAIN_LOG.exists():
            return []
        with open(RETRAIN_LOG, encoding="utf-8") as f:
            return json.load(f)

    def print_status(self):
        stats = self.store.get_stats()
        should, reason = self.should_retrain()
        history = self.get_history()

        print(f"\n{'='*55}")
        print(f"  FEEDBACK LOOP STATUS")
        print(f"{'='*55}")
        print(f"  Total feedback    : {stats.get('total', 0)}")
        print(f"  Pending retrain   : {stats.get('pending', 0)}")
        print(f"  Wrong predictions : {stats.get('wrong_only', 0)}")
        print(f"    False positives : {stats.get('false_positives', 0)} (ham → predicted spam)")
        print(f"    False negatives : {stats.get('false_negatives', 0)} (spam → predicted ham)")
        print(f"  Should retrain    : {'YES ✓' if should else 'NO'} — {reason}")
        print(f"  Retrain history   : {len(history)} runs")
        if history:
            last = history[-1]
            print(f"  Last retrain      : {last['timestamp'][:19]}")
            if last.get("metrics"):
                m = last["metrics"]
                print(f"    Accuracy={m['accuracy']:.4f}  F1={m['f1']:.4f}  AUC={m['auc']:.4f}")
        print(f"{'='*55}\n")


# ── FastAPI endpoints (mounted by api_server.py) ──────────────────────────────

def get_feedback_router(on_feedback=None, on_retrained=None, require_admin=None):
    """
    Returns a FastAPI router with the /feedback endpoints.

    api_server.py mounts it behind API-key auth — these endpoints write
    training data, so they must never be open.

    Args:
        on_feedback  : called as on_feedback(email_id, "HAM"|"SPAM") after a
                       correction is stored, so prediction logs can be joined
        on_retrained : called as on_retrained(model_type) after a successful
                       retrain, so the server can load the new weights
        require_admin: a FastAPI dependency added to POST /retrain only, since
                       retraining replaces the model everyone is served
    """
    from fastapi import APIRouter, Depends, HTTPException
    from pydantic import BaseModel

    router  = APIRouter(prefix="/feedback", tags=["feedback"])
    store   = FeedbackStore()
    manager = RetrainManager()
    retrain_lock = threading.Lock()

    class FeedbackPayload(BaseModel):
        text            : str
        correct_label   : str        # "HAM" or "SPAM"
        predicted_label : str        # "HAM" or "SPAM"
        email_id        : str = ""
        confidence      : float = 0.0
        source          : str = "n8n"

    label_map = {"HAM": 0, "SPAM": 1, "ham": 0, "spam": 1, "0": 0, "1": 1}

    @router.post("")
    def submit_feedback(body: FeedbackPayload):
        correct   = label_map.get(str(body.correct_label), -1)
        predicted = label_map.get(str(body.predicted_label), -1)
        if correct == -1 or predicted == -1:
            raise HTTPException(status_code=400, detail="Invalid label. Use 'HAM' or 'SPAM'.")
        record = store.add(body.text, correct, predicted, body.email_id, body.confidence, body.source)
        if on_feedback and body.email_id:
            on_feedback(body.email_id, "SPAM" if correct else "HAM")
        # Reported only — retraining is started explicitly via POST /feedback/retrain
        # (or the CLI), never as a side effect of submitting one correction.
        due, reason = manager.should_retrain()
        return {
            "stored"        : True,
            "record_id"     : record["id"],
            "was_wrong"     : record["was_wrong"],
            "retrain_due"   : due,
            "retrain_reason": reason,
        }

    @router.get("/stats")
    def feedback_stats():
        return store.get_stats()

    @router.post("/retrain", dependencies=[Depends(require_admin)] if require_admin else [])
    def trigger_retrain(model_type: str = "baseline", force: bool = False):
        """
        Start a retrain in the background and return immediately — training
        takes minutes, far longer than any HTTP client will wait. The outcome
        lands in GET /feedback/history.
        """
        if model_type not in ("baseline", "transformer"):
            raise HTTPException(status_code=400, detail="model_type must be 'baseline' or 'transformer'.")
        if not force:
            due, reason = manager.should_retrain()
            if not due:
                return {"status": "skipped", "reason": reason}
        if not retrain_lock.acquire(blocking=False):
            return {"status": "already_running"}

        def run():
            try:
                result = manager.retrain(model_type=model_type, force=True)
                if result["status"] == "success" and on_retrained:
                    on_retrained(model_type)
            except Exception:
                log.exception("Background retrain crashed")
            finally:
                retrain_lock.release()

        threading.Thread(target=run, name="retrain", daemon=True).start()
        return {
            "status"    : "started",
            "model_type": model_type,
            "detail"    : "Poll GET /feedback/history for the result.",
        }

    @router.get("/history")
    def retrain_history():
        return manager.get_history()

    return router


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Feedback loop manager")
    parser.add_argument("--status",  action="store_true", help="Show feedback status")
    parser.add_argument("--retrain", action="store_true", help="Trigger retraining")
    parser.add_argument("--force",   action="store_true", help="Force retrain even below threshold")
    parser.add_argument("--model",   default="baseline", choices=["baseline", "transformer"])
    parser.add_argument("--min",     type=int, default=0, help="Min feedback samples to retrain")
    parser.add_argument("--add-test", action="store_true", help="Add a test feedback record")
    parser.add_argument("--import-csv", metavar="FILE", help="Load a labelled CSV into the corrections")
    args = parser.parse_args()

    manager = RetrainManager()

    if args.import_csv:
        try:
            print(json.dumps(import_csv(args.import_csv), indent=2))
        except (OSError, ValueError) as e:
            sys.exit(f"Could not import: {e}")

    if args.add_test:
        store = FeedbackStore()
        store.add(
            text="FREE PRIZE! Click here to claim your reward NOW!!!",
            correct_label=1, predicted_label=0,
            email_id="test-001", confidence=0.3, source="manual_test"
        )
        print("Test feedback record added.")

    if args.status:
        manager.print_status()

    if args.retrain:
        result = manager.retrain(model_type=args.model, force=args.force, min_samples=args.min)
        print(json.dumps(result, indent=2))
