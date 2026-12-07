"""
predict.py - Run inference on new emails using a trained model.

Usage (CLI):
    python -m src.predict --model baseline --text "You won a free prize!"
    python -m src.predict --model transformer --text "See you at the meeting."

Usage (Python API):
    from src.predict import SpamPredictor
    predictor = SpamPredictor(model_type="baseline")
    result = predictor.predict("Congratulations! Click here to claim your reward.")
    print(result)  # {'label': 'SPAM', 'confidence': 0.9987, 'spam_prob': 0.9987}
"""

import os
import re
import argparse
import urllib.parse
import numpy as np
from src import config
from src.preprocessor import SpamTokenizer
from src.models.baseline_model import load_baseline_model


LINK = re.compile(r"https?://[^\s'\"<>()\[\]]+", re.I)
IP_HOST = re.compile(r"\d{1,3}(\.\d{1,3}){3}")

# Mail the model cannot read but whose links give it away is labelled spam at
# this probability: over the pipeline's 0.85 confidence bar, under its 0.99
# bar for mail Gmail has put in a category. The site and the extension show it
# as Suspicious, and the workflow labels it only if Gmail did not file it.
LINK_EVIDENCE_PROB = 0.9


def link_evidence(text: str):
    """
    Why the links in an email look like phishing, whatever its language, or
    None. Only signals that no legitimate 2026 mailing-list email set off:
    free hosting with no everyday use in mail (link_image_checker.FREE_HOSTS,
    weight 25) and raw IP addresses.
    """
    from link_image_checker import free_host    # here: it imports requests and bs4

    for url in LINK.findall(text):
        try:
            parts = urllib.parse.urlsplit(url)
            host = (parts.hostname or "").lower()
        except ValueError:
            continue
        hosted = free_host(host, parts.path)
        if hosted and hosted[1] >= 25:
            return f"links to {hosted[0]}"
        if IP_HOST.fullmatch(host):
            return "links to a raw IP address"
    return None


class SpamPredictor:
    """
    Unified predictor for both model stages.

    Args:
        model_type: "baseline" (Keras BiLSTM) or "transformer" (PyTorch BERT)
    """

    def __init__(self, model_type: str = "baseline", model_path: str = None):
        self.model_type = model_type
        self.model_path = model_path
        self._load()

    def _load(self):
        if self.model_type == "baseline":
            self.tokenizer = SpamTokenizer.load()
            self.model = load_baseline_model()
            print("Baseline predictor ready.")

        elif self.model_type == "transformer":
            # trainer.py fine-tunes in PyTorch (transformers >= 5 has no TF
            # models) and saves the best epoch, tokenizer included, straight
            # into TRANSFORMER_MODEL_PATH.
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            model_path = self.model_path or config.TRANSFORMER_MODEL_PATH
            if not os.path.exists(os.path.join(model_path, "config.json")):
                raise FileNotFoundError(
                    f"No fine-tuned model in {model_path}. "
                    f"Train one with: python -m src.trainer --model transformer"
                )
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.hf_tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
            self.model.to(self.device).eval()
            print(f"Transformer predictor ready ({self.device}).")
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def _predict_baseline(self, texts: list) -> np.ndarray:
        """Return spam probabilities using BiLSTM model."""
        encoded = self.tokenizer.encode(texts)
        probs = self.model.predict(encoded, verbose=0).flatten()
        return probs

    def _predict_transformer(self, texts: list) -> np.ndarray:
        """Return spam probabilities using BERT model."""
        import torch

        # Chunked: /v1/classify-batch accepts up to 256 texts, and one BERT
        # forward pass that wide needs several GB on CPU.
        chunk = config.TRANSFORMER["batch_size"]
        probs = []
        for i in range(0, len(texts), chunk):
            encodings = self.hf_tokenizer(
                texts[i:i + chunk],
                max_length=config.TRANSFORMER["max_length"],
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**encodings).logits
            probs.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(probs)

    def predict(self, text: str, threshold: float = 0.5) -> dict:
        """
        Predict a single email.

        Returns:
            dict with keys: label, confidence, spam_prob, ham_prob
        """
        return self.predict_batch([text], threshold)[0]

    def predict_batch(self, texts: list, threshold: float = 0.5) -> list:
        """
        Predict a list of emails. Returns list of dicts.

        threshold is the spam_prob at or above which the label is SPAM.
        spam_prob and ham_prob do not depend on it; confidence is the
        probability of whichever label was assigned. Text the baseline model
        cannot read (see SpamTokenizer.is_readable) gets low_evidence: true,
        and is labelled SPAM only if its links give it away (link_evidence),
        at LINK_EVIDENCE_PROB with the reason in "evidence".
        """
        if not texts:
            return []
        if self.model_type == "baseline":
            probs = self._predict_baseline(texts)
        else:
            probs = self._predict_transformer(texts)

        results = []
        for i, spam_prob in enumerate(probs):
            if self.model_type == "baseline" and not self.tokenizer.is_readable(texts[i]):
                evidence = link_evidence(texts[i])
                if evidence:
                    results.append({
                        "label"       : "SPAM",
                        "confidence"  : LINK_EVIDENCE_PROB,
                        "spam_prob"   : LINK_EVIDENCE_PROB,
                        "ham_prob"    : round(1 - LINK_EVIDENCE_PROB, 4),
                        "low_evidence": True,
                        "evidence"    : evidence,
                    })
                    continue
                # Abstain: not spam, and a 50% that says nothing was learned.
                results.append({
                    "label"       : "HAM",
                    "confidence"  : 0.5,
                    "spam_prob"   : 0.5,
                    "ham_prob"    : 0.5,
                    "low_evidence": True,
                })
                continue
            spam_prob = float(spam_prob)
            label = "SPAM" if spam_prob >= threshold else "HAM"
            confidence = spam_prob if label == "SPAM" else 1 - spam_prob
            results.append({
                "label"      : label,
                "confidence" : round(confidence, 4),
                "spam_prob"  : round(spam_prob, 4),
                "ham_prob"   : round(1 - spam_prob, 4),
            })
        return results


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict spam/ham for an email")
    parser.add_argument("--model", choices=["baseline", "transformer"], default="baseline")
    parser.add_argument("--text", type=str, required=True, help="Email text to classify")
    args = parser.parse_args()

    predictor = SpamPredictor(model_type=args.model)
    result = predictor.predict(args.text)

    print("\n" + "="*40)
    print(f"  Input : {args.text[:80]}...")
    print(f"  Label : {result['label']}")
    print(f"  Spam  : {result['spam_prob']*100:.1f}%")
    print(f"  Ham   : {result['ham_prob']*100:.1f}%")
    print("="*40)
