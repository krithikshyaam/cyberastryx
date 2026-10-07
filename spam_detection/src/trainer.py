"""
trainer.py - Full training pipeline for both model stages.
Fixed for transformers >= 5.0 (PyTorch) + tensorflow >= 2.16

Usage:
    python -m src.trainer --model baseline
    python -m src.trainer --model transformer
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from src import config
from src.data_loader import load_dataset, split_dataset, compute_weights
from src.preprocessor import SpamTokenizer
from src.models.baseline_model import build_bilstm_model, get_baseline_callbacks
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

def train_baseline(splits=None):
    """
    Train the BiLSTM and save it over the served model.

    Args:
        splits: optional (train_df, val_df, test_df); defaults to a split of
                config.DATA_PATH. feedback_loop.py passes augmented splits.

    Returns:
        (y_test, y_pred_prob) for the test split.
    """
    print("\n" + "="*55)
    print("  STAGE 1: BiLSTM Baseline Training")
    print("="*55)

    train_df, val_df, test_df = splits or split_dataset(load_dataset())
    class_weights = compute_weights(train_df["label"].values) if config.USE_CLASS_WEIGHTS else None

    tokenizer = SpamTokenizer()
    tokenizer.fit(train_df["text"])
    tokenizer.save()

    X_train = tokenizer.encode(train_df["text"])
    X_val   = tokenizer.encode(val_df["text"])
    X_test  = tokenizer.encode(test_df["text"])
    y_train = train_df["label"].values
    y_val   = val_df["label"].values
    y_test  = test_df["label"].values

    model = build_bilstm_model(vocab_size=tokenizer.vocab_size)
    os.makedirs(config.BASELINE_MODEL_PATH, exist_ok=True)
    callbacks = get_baseline_callbacks(config.BASELINE_MODEL_PATH)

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
    y_pred_prob = model.predict(X_test, batch_size=256).flatten()
    y_pred = (y_pred_prob > 0.5).astype(int)
    evaluate_model(y_test, y_pred, y_pred_prob, model_name="BiLSTM Baseline")
    save_metrics("baseline", y_test, y_pred_prob)
    plot_training_history(history, save_path=f"{config.REPORTS_DIR}/baseline_training.png")

    print(f"\n✓ Baseline model saved -> {config.BASELINE_MODEL_PATH}")
    return y_test, y_pred_prob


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


def train_transformer(splits=None):
    """
    Fine-tune BERT and save the best epoch to config.TRANSFORMER_MODEL_PATH.

    Args:
        splits: optional (train_df, val_df, test_df); defaults to a split of
                config.DATA_PATH.

    Returns:
        (y_test, y_pred_prob) for the test split.
    """
    print("\n" + "="*55)
    print(f"  STAGE 2: BERT Fine-tuning (PyTorch)")
    print("="*55)

    cfg = config.TRANSFORMER
    y_test, y_pred_prob = fine_tune_transformer(
        model_name=cfg["model_name"],
        save_path=config.TRANSFORMER_MODEL_PATH,
        splits=splits or split_dataset(load_dataset()),
        max_length=cfg["max_length"],
        batch_size=cfg["batch_size"],
        learning_rate=cfg["learning_rate"],
        epochs=cfg["epochs"],
        patience=cfg["patience"],
    )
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
    args = parser.parse_args()

    setup_gpu()
    os.makedirs(config.REPORTS_DIR, exist_ok=True)

    if args.model == "baseline":
        train_baseline()
    else:
        train_transformer()
