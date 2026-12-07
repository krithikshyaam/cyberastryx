"""
Statistics computed from the prediction log by monitoring.py.

Each test writes its own log file, so predictions logged by the API tests
sharing the state directory do not affect the numbers.
"""

import os
import subprocess
import sys

import pytest

from monitoring import MonitoringStats, PredictionLogger

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def stats(tmp_path):
    logger = PredictionLogger(path=tmp_path / "predictions.jsonl")
    # (model label, correct label): one false positive, one true positive,
    # one true negative, one false negative, one never corrected.
    for i, (label, correct) in enumerate([
        ("SPAM", "HAM"), ("SPAM", "SPAM"), ("HAM", "HAM"), ("HAM", "SPAM"), ("SPAM", None),
    ]):
        spam_prob = 0.9 if label == "SPAM" else 0.1
        logger.log("text", spam_prob, label, 0.9, "baseline", 1.0, f"e{i}", correct)
    return MonitoringStats(logger)


def test_error_rates_count_only_corrected_predictions(stats):
    s = stats.compute(days=30)
    assert s["labelled_count"] == 4
    assert s["accuracy"] == 0.5
    assert s["false_positive_rate"] == 0.5
    assert s["false_negative_rate"] == 0.5


def test_dashboard_accuracy_agrees_with_compute(stats):
    assert stats.dashboard(days=30)["accuracy"] == stats.compute(days=30)["accuracy"]


def test_running_with_no_flags_prints_help():
    out = subprocess.run(
        [sys.executable, os.path.join(PROJECT_DIR, "monitoring.py")],
        capture_output=True, text=True, timeout=120,
    )
    assert "usage:" in out.stdout
