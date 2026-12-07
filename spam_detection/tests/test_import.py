"""
Loading labelled mail into the corrections, and the evaluation script's refusal
to report on nothing.
"""

import os
import subprocess
import sys

import pandas as pd
import pytest

import feedback_loop
from feedback_loop import FeedbackStore, import_csv
from src import config


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A feedback store of its own, used by import_csv."""
    path = tmp_path / "feedback.jsonl"
    monkeypatch.setattr(FeedbackStore.__init__, "__defaults__", (path,))
    return FeedbackStore()


def says(label):
    return lambda texts: [{"label": label, "confidence": 0.9} for _ in texts]


def csv(tmp_path, rows):
    path = tmp_path / "labelled.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def test_imports_the_emails_csv_layout_in_production_format(tmp_path, store):
    path = csv(tmp_path, [{"subject": 'Say "hi"', "from": "a@b.c", "snippet": "body", "true_label": 0}])
    assert import_csv(path, says("HAM"))["imported"] == 1
    assert store.load_all()[0]["text"] == "Subject: Say 'hi' From: a@b.c body"


def test_imports_the_text_and_label_layout_and_counts_wrong_predictions(tmp_path, store):
    path = csv(tmp_path, [{"text": "newsletter", "label": 0}, {"text": "prize", "label": 1}])
    counts = import_csv(path, says("SPAM"))
    assert (counts["imported"], counts["wrong"]) == (2, 1)
    assert [r["was_wrong"] for r in store.load_all()] == [True, False]
    assert all(r["source"] == "import" for r in store.load_all())


def test_importing_twice_adds_nothing(tmp_path, store):
    path = csv(tmp_path, [{"text": "one", "label": 0}, {"text": "one", "label": 0}])
    assert import_csv(path, says("HAM"))["duplicates"] == 1
    assert import_csv(path, says("HAM"))["imported"] == 0
    assert len(store.load_all()) == 1


def test_the_quality_gates_own_emails_are_refused(tmp_path, store):
    inbox = pd.read_csv(os.path.join(config.BASE_DIR, "emails.csv"), keep_default_na=False)
    counts = import_csv(os.path.join(config.BASE_DIR, "emails.csv"), says("HAM"))
    assert counts["gate_test_emails"] == len(inbox)
    assert store.load_all() == []


def test_empty_rows_are_skipped(tmp_path, store):
    path = csv(tmp_path, [{"text": "   ", "label": 0}])
    assert import_csv(path, says("HAM"))["empty"] == 1


@pytest.mark.parametrize("rows,message", [
    ([{"text": "x", "label": "spam"}], "0 or 1"),
    ([{"body": "x"}], "columns"),
])
def test_a_bad_file_is_refused_and_nothing_is_stored(tmp_path, store, rows, message):
    with pytest.raises(ValueError, match=message):
        import_csv(csv(tmp_path, rows), says("HAM"))
    assert store.load_all() == []


def test_the_evaluation_refuses_to_report_when_nothing_was_scored(tmp_path):
    out = tmp_path / "eval"
    result = subprocess.run(
        [sys.executable, os.path.join(config.BASE_DIR, "evaluate_classifier_api.py"),
         "--input", os.path.join(config.BASE_DIR, "sample_data", "sample_emails.csv"),
         "--url", "http://127.0.0.1:9/v1/classify", "--api-key", "x", "--timeout", "1", "--out-dir", str(out)],
        capture_output=True, text=True, timeout=120, encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert result.returncode != 0
    assert "Is the API running" in result.stderr
    assert not out.exists()


@pytest.mark.parametrize("script,args", [
    ("feedback_loop.py", ["--status"]),
    ("advanced_models.py", ["--list"]),
])
def test_the_command_line_tools_start(script, args):
    # Run for real: pandas loaded before TensorFlow only fails in a fresh
    # process, which the in-process tests never are.
    result = subprocess.run(
        [sys.executable, os.path.join(config.BASE_DIR, script), *args],
        capture_output=True, text=True, timeout=120, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert result.returncode == 0, result.stderr[-500:]
