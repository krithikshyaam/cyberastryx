"""
Training replaces the served model and its tokenizer together, or not at all.

Each test trains for one epoch on the sample emails, with every output path
pointed at a temporary directory, so the real model is never touched.
"""

import json
import os

import pandas as pd
import pytest

from src import config, model_info, quality_gate, trainer


@pytest.fixture
def served(tmp_path, monkeypatch, samples):
    model_dir = tmp_path / "models" / "baseline_bilstm"
    model_dir.mkdir(parents=True)
    paths = {
        "BASELINE_MODEL_PATH": str(model_dir),
        "TOKENIZER_PATH": str(tmp_path / "models" / "tokenizer.json"),
        "REPORTS_DIR": str(tmp_path / "reports"),
        "LOGS_DIR": str(tmp_path / "logs"),
    }
    for name, value in paths.items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setitem(config.BASELINE, "epochs", 1)

    # What is "being served" before the retrain.
    (model_dir / "best_model.keras").write_bytes(b"old model")
    with open(paths["TOKENIZER_PATH"], "w") as f:
        f.write("old tokenizer")

    df = samples[samples["kind"].isin(["spam", "legit"])]
    df = pd.DataFrame({
        "text": (df["subject"] + " " + df["snippet"]).tolist(),
        "label": df["true_label"].astype(int).tolist(),
    })
    return paths, (df, df, df)


def test_a_finished_retrain_installs_model_and_tokenizer_together(served):
    paths, splits = served
    trainer.train_baseline(splits, gate=False)

    model_file = os.path.join(paths["BASELINE_MODEL_PATH"], "best_model.keras")
    assert open(model_file, "rb").read() != b"old model"
    assert json.load(open(paths["TOKENIZER_PATH"])) != "old tokenizer"
    assert not os.path.exists(paths["BASELINE_MODEL_PATH"] + ".staging")
    # The recorded metrics belong to the installed file.
    metrics = json.load(open(model_info.metrics_path("baseline")))
    assert metrics["fingerprint"] == model_info.fingerprint(model_file)


def test_a_retrain_that_fails_leaves_the_served_files_alone(served, monkeypatch):
    paths, splits = served

    def broken(*args, **kwargs):
        raise RuntimeError("evaluation crashed")

    monkeypatch.setattr(trainer, "evaluate_model", broken)
    with pytest.raises(RuntimeError):
        trainer.train_baseline(splits, gate=False)

    model_file = os.path.join(paths["BASELINE_MODEL_PATH"], "best_model.keras")
    assert open(model_file, "rb").read() == b"old model"
    assert open(paths["TOKENIZER_PATH"]).read() == "old tokenizer"


def test_a_model_the_gate_rejects_is_not_installed_and_touches_no_reports(served, monkeypatch):
    paths, splits = served

    def reject(*args):
        raise quality_gate.QualityGateRejected({"reasons": ["inbox: archives 4 legitimate emails"]})

    monkeypatch.setattr(quality_gate, "check", reject)
    with pytest.raises(quality_gate.QualityGateRejected):
        trainer.train_baseline(splits)

    model_file = os.path.join(paths["BASELINE_MODEL_PATH"], "best_model.keras")
    assert open(model_file, "rb").read() == b"old model"
    assert open(paths["TOKENIZER_PATH"]).read() == "old tokenizer"
    assert os.path.exists(paths["BASELINE_MODEL_PATH"] + ".staging/best_model.keras")
    assert not os.path.exists(os.path.join(paths["REPORTS_DIR"], "bilstm_baseline_confusion.png"))


def test_gate_test_emails_are_never_trained_on(tmp_path):
    from feedback_loop import DatasetAugmenter

    inbox = pd.read_csv(os.path.join(config.BASE_DIR, "emails.csv"), keep_default_na=False)
    row = inbox.iloc[0]
    held_out = f"Subject: {row['subject']} From: {row['from']} any body at all".replace('"', "'")
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame({
        "text": [f"email number {i}" for i in range(40)], "label": [i % 2 for i in range(40)],
    }).to_csv(corpus, index=False)
    records = [
        {"text": held_out, "correct_label": 0, "was_wrong": True},
        {"text": "a modern newsletter", "correct_label": 0, "was_wrong": True},
    ]
    (train, val, test), _ = DatasetAugmenter(str(corpus)).build_splits(records, output_path=tmp_path / "out.csv")
    texts = pd.concat([train, val, test])["text"].tolist()
    assert held_out not in texts
    assert "a modern newsletter" in texts


SCORE = {"inbox": {"legit_archived": 0, "legit_total": 20, "spam_caught": 10, "spam_total": 10}}


def scored(legit, spam):
    return {"inbox": {**SCORE["inbox"], "legit_archived": legit, "spam_caught": spam}}


@pytest.mark.parametrize("candidate,refused", [
    (scored(0, 10), False),     # the same
    (scored(4, 10), True),      # archives legitimate mail: today's retrained model
    (scored(3, 9), True),       # both worse: the model committed in 3e0f13c
    (scored(0, 9), True),       # misses spam
])
def test_judge_refuses_anything_worse_than_the_served_model(candidate, refused):
    assert bool(quality_gate.judge(candidate, SCORE)) is refused


def test_judge_allows_recovery_from_a_bad_served_model():
    assert quality_gate.judge(scored(1, 10), scored(3, 9)) == []


def test_with_no_served_model_legitimate_mail_must_be_left_alone():
    assert quality_gate.judge(scored(1, 10), None)
    assert not quality_gate.judge(scored(0, 5), None)


def test_the_served_model_passes_against_itself():
    report = quality_gate.score(config.BASELINE_MODEL_PATH, config.TOKENIZER_PATH)
    assert report["inbox"]["legit_archived"] == 0 and report["inbox"]["spam_caught"] == 10
    assert report["samples"]["legit_archived"] == 0 and report["samples"]["spam_caught"] == 8
    assert quality_gate.judge(report, report) == []


@pytest.fixture
def bert(tmp_path, monkeypatch):
    """BERT training that writes a stand-in model folder instead of fine-tuning."""
    import numpy as np

    target = tmp_path / "bert_spam"
    target.mkdir()
    (target / "config.json").write_text("installed")
    monkeypatch.setattr(config, "TRANSFORMER_MODEL_PATH", str(target))
    monkeypatch.setattr(config, "REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setattr(trainer, "evaluate_model", lambda *a, **k: None)
    monkeypatch.setattr(trainer, "save_metrics", lambda *a, **k: None)

    def fine_tune(save_path, **kwargs):
        os.makedirs(save_path, exist_ok=True)
        with open(os.path.join(save_path, "config.json"), "w") as f:
            f.write("new")
        return np.array([0, 1]), np.array([0.1, 0.9])

    monkeypatch.setattr(trainer, "fine_tune_transformer", fine_tune)
    return target


def test_a_bert_retrain_the_gate_refuses_is_not_installed(bert, monkeypatch):
    def reject(stage):
        raise quality_gate.QualityGateRejected({"reasons": ["inbox: archives 3 legitimate emails"]})

    monkeypatch.setattr(quality_gate, "check_transformer", reject)
    with pytest.raises(quality_gate.QualityGateRejected):
        trainer.train_transformer(splits=("train", "val", "test"))
    assert (bert / "config.json").read_text() == "installed"
    assert open(str(bert) + ".staging/config.json").read() == "new"


def test_a_bert_retrain_the_gate_passes_replaces_the_installed_one(bert, monkeypatch):
    checked = []
    monkeypatch.setattr(quality_gate, "check_transformer", lambda stage: checked.append(stage) or {"candidate": {}})
    trainer.train_transformer(splits=("train", "val", "test"))
    assert checked == [str(bert) + ".staging"]
    assert (bert / "config.json").read_text() == "new"
    assert not os.path.exists(str(bert) + ".staging") and not os.path.exists(str(bert) + ".old")


def test_the_gate_scores_any_model_by_its_spam_probabilities(samples):
    import numpy as np

    sets = {"samples": samples[samples["kind"].isin(["spam", "legit"])]}
    always_spam = quality_gate._score(lambda texts: np.full(len(texts), 0.999), lambda t: True, sets)
    never_spam = quality_gate._score(lambda texts: np.zeros(len(texts)), lambda t: True, sets)
    assert always_spam["samples"]["legit_archived"] == always_spam["samples"]["legit_total"]
    assert never_spam["samples"]["spam_caught"] == 0
    assert quality_gate.judge(always_spam, never_spam)
