"""
phishing_url_model.py - A small trained classifier for phishing hostnames.

Trained on the PhiUSIIL Phishing URL dataset (UCI, CC BY 4.0). It reads the
hostname only, on purpose: every legitimate URL in that dataset is a bare
homepage, so a model given whole URLs learns "has a path means phishing" and
flags nearly every real link while scoring 99% on the dataset.

It is one signal among the heuristics in link_image_checker.py, not a verdict.
The weights are plain arrays (no pickle), so loading the file runs no code.

Train it (downloads the dataset to data/raw/, which git ignores):
    python phishing_url_model.py --train
"""

import argparse
import io
import json
import os
import urllib.parse
import urllib.request
import zipfile

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_HERE, "outputs", "models", "phishing_url", "weights.npz")
METRICS_PATH = os.path.join(_HERE, "outputs", "reports", "phishing_url_metrics.json")
DATASET_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
DATASET_ZIP = os.path.join(_HERE, "data", "raw", "phiusiil.zip")

N_FEATURES = 2 ** 17
NGRAMS = (3, 5)

# Set above every legitimate sender in emails.csv: the highest, mail.google.com
# and github.com, score just under 0.9. Few phishing hosts clear it, but the
# ones that do are nearly always right.
SIGNAL_THRESHOLD = 0.95


def hostname(url: str) -> str:
    """The lowercase hostname without a leading www., or "" if there is none."""
    url = url.strip()
    if "://" not in url:
        url = "http://" + url
    try:
        host = urllib.parse.urlsplit(url).hostname or ""
    except ValueError:
        return ""
    host = host.lower().rstrip(".")
    if " " in host:
        return ""
    return host[4:] if host.startswith("www.") else host


def _vectorizer():
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(analyzer="char", ngram_range=NGRAMS, n_features=N_FEATURES, alternate_sign=False)


class PhishingUrlModel:
    def __init__(self, weights: np.ndarray, intercept: float):
        self.weights, self.intercept = weights, intercept
        self.vectorizer = _vectorizer()

    @classmethod
    def load(cls, path: str = MODEL_PATH):
        """The saved model, or None if it has not been trained."""
        if not os.path.exists(path):
            return None
        with np.load(path, allow_pickle=False) as f:
            return cls(f["weights"], float(f["intercept"]))

    def probabilities(self, hosts: list) -> np.ndarray:
        scores = self.vectorizer.transform(hosts) @ self.weights + self.intercept
        return 1 / (1 + np.exp(-scores))

    def score(self, url: str):
        """Probability that the URL's host is a phishing host; None without a host."""
        host = hostname(url)
        return float(self.probabilities([host])[0]) if host else None


def load_hosts(zip_path: str = DATASET_ZIP):
    """(hosts, labels) with 1 = phishing. The dataset's own label is 1 = legitimate."""
    import pandas as pd

    if not os.path.exists(zip_path):
        os.makedirs(os.path.dirname(zip_path), exist_ok=True)
        print(f"Downloading {DATASET_URL}")
        tmp = zip_path + ".part"
        urllib.request.urlretrieve(DATASET_URL, tmp)
        os.replace(tmp, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), usecols=["URL", "label"])
    df["host"] = df["URL"].map(hostname)
    df["phishing"] = 1 - df["label"]
    df = df[df["host"] != ""]
    # One row per host, and none with both labels.
    agreed = df.groupby("host")["phishing"].nunique() == 1
    df = df[df["host"].isin(agreed[agreed].index)].drop_duplicates("host")
    return df["host"].tolist(), df["phishing"].to_numpy()


def train(zip_path: str = DATASET_ZIP) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit

    hosts, labels = load_hosts(zip_path)
    # Split by registered domain, so sub.example.com cannot sit in train while
    # example.com is tested: that would measure memory, not judgement.
    groups = [".".join(h.split(".")[-2:]) for h in hosts]
    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(hosts, labels, groups))

    vectorizer = _vectorizer()
    X = vectorizer.transform(hosts)
    clf = LogisticRegression(C=1.0, max_iter=300, class_weight="balanced")
    clf.fit(X[train_idx], labels[train_idx])

    model = PhishingUrlModel(clf.coef_[0].astype(np.float32), float(clf.intercept_[0]))
    probs = model.probabilities([hosts[i] for i in test_idx])
    y = labels[test_idx]
    metrics = {
        "dataset"      : "PhiUSIIL Phishing URL (UCI, CC BY 4.0), hostnames only",
        "hosts"        : len(hosts),
        "test_hosts"   : int(len(y)),
        "auc"          : round(float(roc_auc_score(y, probs)), 4),
        "avg_precision": round(float(average_precision_score(y, probs)), 4),
        "threshold"    : SIGNAL_THRESHOLD,
        "precision"    : round(float(precision_score(y, probs >= SIGNAL_THRESHOLD, zero_division=0)), 4),
        "recall"       : round(float(recall_score(y, probs >= SIGNAL_THRESHOLD, zero_division=0)), 4),
    }

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    np.savez_compressed(MODEL_PATH, weights=model.weights, intercept=np.array(model.intercept))
    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"Saved {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1e6:.1f} MB)")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phishing hostname classifier")
    parser.add_argument("--train", action="store_true", help="Download the dataset if needed and train")
    parser.add_argument("--url", help="Score one URL")
    args = parser.parse_args()
    if args.train:
        train()
    if args.url:
        loaded = PhishingUrlModel.load()
        print("Not trained yet; run with --train." if loaded is None else loaded.score(args.url))
    if not args.train and not args.url:
        parser.print_help()
