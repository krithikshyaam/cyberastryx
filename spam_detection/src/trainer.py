"""
trainer.py - Full training pipeline for both model stages.
Fixed for transformers >= 5.0 (PyTorch) + tensorflow >= 2.16

Usage:
    python -m src.trainer --model baseline
    python -m src.trainer --model transformer
"""

import os
import shutil
import time
import argparse
import numpy as np
import tensorflow as tf
from src import config, quality_gate
from src.data_loader import load_dataset, split_dataset, compute_weights
from src.preprocessor import SpamTokenizer
from src.models.baseline_model import build_bilstm_model, get_baseline_callbacks, load_baseline_model
from src.evaluator import evaluate_model, plot_training_history
from src.model_info import save_metrics


def setup_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"GPU detected: {[g.name for g in gpus]}")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("No GPU detected — training on CPU.")


# ─────────────────────────────────────────────
# Stage 1: BiLSTM Baseline
# ─────────────────────────────────────────────

def train_baseline(splits=None, gate: bool = True):
    """
    Train the BiLSTM and save it over the served model.

    Args:
        splits: optional (train_df, val_df, test_df); defaults to a split of
                config.DATA_PATH. feedback_loop.py passes augmented splits.
        gate  : refuse to install a model that does worse on real mail than the
                served one (src/quality_gate.py). It stays in the .staging folder.

    Returns:
        (y_test, y_pred_prob) for the test split.

    Raises:
        quality_gate.QualityGateRejected: the new model was not installed.
    """
    print("\n" + "="*55)
    print("  STAGE 1: BiLSTM Baseline Training")
    print("="*55)

    train_df, val_df, test_df = splits or split_dataset(load_dataset())
    class_weights = compute_weights(train_df["label"].values) if config.USE_CLASS_WEIGHTS else None

    # Train into a staging folder. The tokenizer and the model must always be
    # replaced together: a new vocabulary with the old weights (a retrain that
    # failed or was stopped midway) gives wrong answers with no error at all.
    stage = config.BASELINE_MODEL_PATH + ".staging"
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    stage_tokenizer = os.path.join(stage, os.path.basename(config.TOKENIZER_PATH))

    tokenizer = SpamTokenizer()
    tokenizer.fit(train_df["text"])
    tokenizer.save(stage_tokenizer)

    X_train = tokenizer.encode(train_df["text"])
    X_val   = tokenizer.encode(val_df["text"])
    X_test  = tokenizer.encode(test_df["text"])
    y_train = train_df["label"].values
    y_val   = val_df["label"].values
    y_test  = test_df["label"].values

    model = build_bilstm_model(vocab_size=tokenizer.vocab_size)
    callbacks = get_baseline_callbacks(stage)

    cfg = config.BASELINE
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=cfg["batch_size"],
        epochs=cfg["epochs"],
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    print("\n" + "="*55)
    print("  BASELINE — TEST EVALUATION")
    print("="*55)
    # Score the checkpoint file, which is what will be served, rather than
    # whatever weights training left in memory.
    model = load_baseline_model(stage)
    y_pred_prob = model.predict(X_test, batch_size=256).flatten()
    y_pred = (y_pred_prob > 0.5).astype(int)
    # Before the reports: a refused model must not overwrite the served one's plots.
    if gate:
        report = quality_gate.check(stage, stage_tokenizer)
        print(f"Quality gate passed: {report['candidate']}")
    evaluate_model(y_test, y_pred, y_pred_prob, model_name="BiLSTM Baseline")

    _install_baseline(stage, stage_tokenizer)
    save_metrics("baseline", y_test, y_pred_prob)   # fingerprints the installed file
    plot_training_history(history, save_path=f"{config.REPORTS_DIR}/baseline_training.png")

    print(f"\n✓ Baseline model saved -> {config.BASELINE_MODEL_PATH}")
    return y_test, y_pred_prob


def _install_baseline(stage: str, stage_tokenizer: str):
    """Move a finished model and its tokenizer from staging over the served ones."""
    os.makedirs(config.BASELINE_MODEL_PATH, exist_ok=True)
    moves = [
        (os.path.join(stage, "best_model.keras"), os.path.join(config.BASELINE_MODEL_PATH, "best_model.keras")),
        (stage_tokenizer, config.TOKENIZER_PATH),
    ]
    for src, dst in moves:
        # On Windows the swap fails while anything (OneDrive sync, antivirus)
        # has the target open for a moment; that passes, so retry briefly.
        for attempt in range(50):
            try:
                os.replace(src, dst)
                break
            except PermissionError:
                if attempt == 49:
                    raise
                time.sleep(0.1)
    shutil.rmtree(stage, ignore_errors=True)


def _install_transformer(stage: str):
    """Swap a staged BERT folder in for the installed one."""
    target = config.TRANSFORMER_MODEL_PATH
    old = target + ".old"
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(target):
        os.replace(target, old)
    os.replace(stage, target)
    shutil.rmtree(old, ignore_errors=True)


# ─────────────────────────────────────────────
# Stage 2: Transformer Fine-tuning (PyTorch)
# ─────────────────────────────────────────────

def fine_tune_transformer(
    model_name: str,
    save_path: str,
    splits,
    max_length: int,
    batch_size: int,
    learning_rate: float,
    epochs: int,
    patience: int = None,
    class_weights: dict = None,
):
    """
    Fine-tune any HuggingFace sequence classifier and save its best epoch
    (by validation accuracy), tokenizer included, to save_path.

    Shared by train_transformer below and advanced_models.py.

    Args:
        splits       : (train_df, val_df, test_df) with "text" and "label" columns
        patience     : stop after this many epochs without a better val accuracy
        class_weights: optional {0: w_ham, 1: w_spam} for the training loss

    Returns:
        (y_test, y_pred_prob) for the test split, scored with the saved epoch.
    """
    import torch
    from torch.optim import AdamW
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from src.models.transformer_model import build_bert_dataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    train_df, val_df, test_df = splits
    hf_tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_loader = build_bert_dataset(train_df["text"], train_df["label"], hf_tokenizer, batch_size, shuffle=True, max_length=max_length)
    val_loader   = build_bert_dataset(val_df["text"],   val_df["label"],   hf_tokenizer, batch_size, max_length=max_length)
    test_loader  = build_bert_dataset(test_df["text"],  test_df["label"],  hf_tokenizer, batch_size, max_length=max_length)

    print(f"Loading pretrained model: {model_name}")
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    weight = None
    if class_weights:
        weight = torch.tensor([class_weights[0], class_weights[1]], dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)

    best_val_acc = -1   # so epoch 1 always saves, and the reload below has a checkpoint
    stale_epochs = 0
    os.makedirs(save_path, exist_ok=True)

    for epoch in range(epochs):
        # Train
        model.train()
        total_loss = correct = total = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total

        # Validate
        model.eval()
        val_correct = val_total = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = outputs.logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total
        print(f"Epoch {epoch+1}/{epochs} — loss: {total_loss/len(train_loader):.4f} — acc: {train_acc:.4f} — val_acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            stale_epochs = 0
            model.save_pretrained(save_path)
            hf_tokenizer.save_pretrained(save_path)
            print(f"  ✓ Best model saved (val_acc={val_acc:.4f})")
        else:
            stale_epochs += 1
            if patience and stale_epochs >= patience:
                print(f"  Early stopping: no improvement in {patience} epoch(s).")
                break

    # Evaluate the checkpoint that was saved, not whatever the last epoch left
    # in memory — the saved one is what predict.py serves.
    model = AutoModelForSequenceClassification.from_pretrained(save_path).to(device)
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            all_probs.extend(torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy())
            all_labels.extend(batch["labels"].numpy())

    return np.array(all_labels), np.array(all_probs)


def train_transformer(splits=None, gate: bool = True):
    """
    Fine-tune BERT and install the best epoch at config.TRANSFORMER_MODEL_PATH.

    Args:
        splits: optional (train_df, val_df, test_df); defaults to a split of
                config.DATA_PATH.
        gate  : refuse to install a model that does worse on real mail than the
                installed one (src/quality_gate.py). It stays in the .staging folder.

    Returns:
        (y_test, y_pred_prob) for the test split.

    Raises:
        quality_gate.QualityGateRejected: the new model was not installed.
    """
    print("\n" + "="*55)
    print(f"  STAGE 2: BERT Fine-tuning (PyTorch)")
    print("="*55)

    stage = config.TRANSFORMER_MODEL_PATH + ".staging"
    shutil.rmtree(stage, ignore_errors=True)
    cfg = config.TRANSFORMER
    y_test, y_pred_prob = fine_tune_transformer(
        model_name=cfg["model_name"],
        save_path=stage,
        splits=splits or split_dataset(load_dataset()),
        max_length=cfg["max_length"],
        batch_size=cfg["batch_size"],
        learning_rate=cfg["learning_rate"],
        epochs=cfg["epochs"],
        patience=cfg["patience"],
    )
    if gate:
        report = quality_gate.check_transformer(stage)
        print(f"Quality gate passed: {report['candidate']}")
    _install_transformer(stage)
    evaluate_model(y_test, (y_pred_prob > 0.5).astype(int), y_pred_prob, model_name="BERT")
    save_metrics("transformer", y_test, y_pred_prob)
    print(f"\n✓ BERT model saved -> {config.TRANSFORMER_MODEL_PATH}")
    return y_test, y_pred_prob


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train spam detection model")
    parser.add_argument("--model", choices=["baseline", "transformer"], default="baseline")
    parser.add_argument("--skip-gate", action="store_true",
                        help="Install the new model even if it does worse on real mail than the installed one")
    parser.add_argument("--modern", action="store_true",
                        help="Add the modern mail in data/modern/ (build it with modern_data.py)")
    args = parser.parse_args()

    setup_gpu()
    os.makedirs(config.REPORTS_DIR, exist_ok=True)

    splits, held = None, None
    if args.modern:
        import modern_data

        splits, held = modern_data.extend(split_dataset(load_dataset()))
        if held is None:
            raise SystemExit("No modern data on this machine. Build it first: python modern_data.py --download")
        print(f"Modern mail added: {len(splits[0]):,} training rows; {len(held):,} held out to measure on.")

    if args.model == "baseline":
        try:
            train_baseline(splits, gate=not args.skip_gate)
        except quality_gate.QualityGateRejected as e:
            print(f"\nNOT INSTALLED: {e}")
            print(f"The served model is unchanged. The new one is in {config.BASELINE_MODEL_PATH}.staging")
            raise SystemExit(1)
        if held is not None:
            model, tokenizer = load_baseline_model(), SpamTokenizer.load()
            readable = lambda texts: np.array([tokenizer.is_readable(t) for t in texts])
            score = lambda texts: model.predict(tokenizer.encode(texts), verbose=0).flatten() * readable(texts)
            print("\nOn modern mail it never saw (the decision rule applied):")
            for name, value in modern_data.evaluate(score, held).items():
                print(f"  {name}: {value}")
    else:
        try:
            train_transformer(splits, gate=not args.skip_gate)
        except quality_gate.QualityGateRejected as e:
            print(f"\nNOT INSTALLED: {e}")
            print(f"The installed model is unchanged. The new one is in {config.TRANSFORMER_MODEL_PATH}.staging")
            raise SystemExit(1)
