"""
quality_gate.py - A retrained model must prove itself on real mail before it is served.

The score on the training corpus's test split cannot choose a model: three
models all near 99.5% archived 0, 3 and 4 of the 20 legitimate emails in
emails.csv. So a candidate is scored with the pipeline's decision rule on that
real-inbox set and on the sample emails, against the model being served, and
is refused if it archives more legitimate mail or catches less spam.

The sets are small, so this catches a worse model; it cannot prove a better one.
"""

import json
import os

import numpy as np
import pandas as pd

from src import config
from src.models.baseline_model import load_baseline_model
from src.preprocessor import SpamTokenizer

class QualityGateRejected(Exception):
    """The candidate is worse on real mail than the model being served."""

    def __init__(self, report: dict):
        super().__init__("; ".join(report["reasons"]))
        self.report = report


def _load_sets() -> dict:
    inbox = pd.read_csv(os.path.join(config.BASE_DIR, "emails.csv"), keep_default_na=False)
    samples = pd.read_csv(os.path.join(config.BASE_DIR, "sample_data", "sample_emails.csv"), keep_default_na=False)
    return {"inbox": inbox, "samples": samples[samples["kind"].isin(["spam", "legit"])]}


def holdout_prefixes() -> tuple:
    """
    The start of the production text of every email the gate judges by. They
    must never be trained on: a model tested on its own training mail passes
    whatever it is like.
    """
    from evaluate_classifier_api import build_email_text

    prefixes = set()
    for df in _load_sets().values():
        for _, row in df.iterrows():
            prefixes.add(build_email_text(row.drop("snippet")))
    return tuple(prefixes)


def score(model_dir: str, tokenizer_path: str, sets: dict = None) -> dict:
    """What a BiLSTM would do to each labelled set, under the pipeline's rule."""
    model = load_baseline_model(model_dir)
    tokenizer = SpamTokenizer.load(tokenizer_path)
    return _score(
        lambda texts: model.predict(tokenizer.encode(texts), batch_size=64, verbose=0).flatten(),
        tokenizer.is_readable, sets,
    )


def score_transformer(model_dir: str, sets: dict = None) -> dict:
    """What a fine-tuned BERT would do to each labelled set. It never abstains."""
    from src.predict import SpamPredictor

    return _score(SpamPredictor("transformer", model_path=model_dir)._predict_transformer, lambda text: True, sets)


def _score(probabilities, readable, sets: dict = None) -> dict:
    from evaluate_classifier_api import apply_workflow_rule, build_email_text

    out = {}
    for name, df in (sets or _load_sets()).items():
        texts = df.apply(build_email_text, axis=1).tolist()
        probs = np.asarray(probabilities(texts), dtype=float)
        readable_mask = np.array([readable(t) for t in texts])
        labels = np.where((probs >= 0.5) & readable_mask, "SPAM", "HAM")
        scored = apply_workflow_rule(df.assign(
            spam_prob=probs, pred_label=labels, confidence=np.where(probs >= 0.5, probs, 1 - probs),
        ))
        archived = (scored["pred_label_adjusted"] == "SPAM").to_numpy()
        spam = df["true_label"].astype(int).to_numpy() == 1
        out[name] = {
            "legit_archived": int((archived & ~spam).sum()),
            "legit_total"   : int((~spam).sum()),
            "spam_caught"   : int((archived & spam).sum()),
            "spam_total"    : int(spam.sum()),
        }
    return out


def judge(candidate: dict, current: dict = None) -> list:
    """Why the candidate must not replace the current model; empty if it may."""
    reasons = []
    for name, result in candidate.items():
        before = (current or {}).get(name)
        if before is None:
            # Nothing to compare with: at least leave legitimate mail alone.
            if result["legit_archived"]:
                reasons.append(f"{name}: archives {result['legit_archived']} legitimate emails")
            continue
        if result["legit_archived"] > before["legit_archived"]:
            reasons.append(f"{name}: archives {result['legit_archived']} legitimate emails, the served model {before['legit_archived']}")
        if result["spam_caught"] < before["spam_caught"]:
            reasons.append(f"{name}: catches {result['spam_caught']} spam emails, the served model {before['spam_caught']}")
    return reasons


def check(model_dir: str, tokenizer_path: str) -> dict:
    """Score a BiLSTM candidate against the served one. Raises QualityGateRejected if it is worse."""
    sets = _load_sets()
    candidate = score(model_dir, tokenizer_path, sets)
    try:
        current = score(config.BASELINE_MODEL_PATH, config.TOKENIZER_PATH, sets)
    except (OSError, ValueError):
        current = None      # no usable served model, so the absolute bar applies
    return _verdict("baseline", candidate, current)


def check_transformer(model_dir: str) -> dict:
    """Score a BERT candidate against the installed one, if any. Raises QualityGateRejected if it is worse."""
    sets = _load_sets()
    candidate = score_transformer(model_dir, sets)
    installed = os.path.exists(os.path.join(config.TRANSFORMER_MODEL_PATH, "config.json"))
    current = score_transformer(config.TRANSFORMER_MODEL_PATH, sets) if installed else None
    return _verdict("transformer", candidate, current)


def _verdict(model_type: str, candidate: dict, current) -> dict:
    reasons = judge(candidate, current)
    report = {"passed": not reasons, "reasons": reasons, "candidate": candidate, "served": current}
    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    with open(os.path.join(config.REPORTS_DIR, f"{model_type}_quality_gate.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    if reasons:
        raise QualityGateRejected(report)
    return report
