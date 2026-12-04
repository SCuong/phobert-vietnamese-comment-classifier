"""
PhoBERT (vinai/phobert-base-v2) Sequence Classification for Vietnamese Social Media Comments.

Phase vn-social-005:
- Reconstructs and asserts frozen canonical split (SHA-256 fingerprint).
- Applies deterministic PyVi word segmentation followed by official PhoBERT tokenizer.
- Evaluates exclusively on canonical Validation set (Test partition strictly sealed).
- Trains with PyTorch AdamW and linear warmup schedule with intra-op CPU/GPU acceleration.
- Selects optimal checkpoint strictly by Validation Macro F1.
- Generates publication figures, training curves, confusion matrices, and detailed error metrics.
- Enforces strict prediction/probability invariants across all 735 validation samples.
"""

import argparse
import datetime
import importlib.metadata
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import Config, default_config, experiment_config
from src.data import create_leak_free_split, load_dataset
from src.preprocess import detect_linguistic_phenomena, segment_vietnamese
from src.utils import load_json, save_json, set_seed, setup_logger

logger = setup_logger("phobert")

CANONICAL_SPLIT_FINGERPRINT = (
    "0dbca436b68ca937f3eee0535d766599501bb85e72b95bf0058d5fd1a75e9a10"
)
CANONICAL_TRAIN_ROWS = 3422
CANONICAL_VAL_ROWS = 735
CANONICAL_TEST_ROWS = 739

BASELINE_VAL_MACRO_F1 = 0.7892
BASELINE_VAL_ACCURACY = 0.7905


def verify_and_load_split(
    config: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Load dataset, apply leak-free stratified group splitting, and assert
    split fingerprint and row counts match canonical constants.
    Test partition is strictly sealed and never returned for model use.
    """
    logger.info("Loading canonical dataset for PhoBERT...")
    df = load_dataset(config.raw_data_file)

    train_df, val_df, test_df, manifest = create_leak_free_split(df, config)

    # 1. Assert Split Fingerprint
    actual_fingerprint = manifest["split_fingerprint"]["assignment_sha256"]
    if actual_fingerprint != CANONICAL_SPLIT_FINGERPRINT:
        err_msg = (
            f"CRITICAL: Split fingerprint mismatch!\n"
            f"Expected: {CANONICAL_SPLIT_FINGERPRINT}\n"
            f"Actual:   {actual_fingerprint}\n"
            f"Aborting execution."
        )
        logger.error(err_msg)
        raise ValueError(err_msg)

    # 2. Assert Row Counts
    if len(train_df) != CANONICAL_TRAIN_ROWS:
        raise ValueError(
            f"Train rows mismatch: expected {CANONICAL_TRAIN_ROWS}, got {len(train_df)}"
        )
    if len(val_df) != CANONICAL_VAL_ROWS:
        raise ValueError(
            f"Val rows mismatch: expected {CANONICAL_VAL_ROWS}, got {len(val_df)}"
        )
    if len(test_df) != CANONICAL_TEST_ROWS:
        raise ValueError(
            f"Test rows mismatch: expected {CANONICAL_TEST_ROWS}, got {len(test_df)}"
        )

    logger.info(
        f"Canonical split verified! Fingerprint: {actual_fingerprint} "
        f"(Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)} [SEALED])"
    )

    # Strictly seal Test set: explicitly delete from memory
    del test_df
    logger.info("Test partition sealed (unloaded from memory).")

    return train_df, val_df, manifest


def inspect_execution_environment() -> Dict[str, Any]:
    """Inspect and log actual PyTorch build, CUDA runtime availability, and compute device."""
    torch_version = torch.__version__
    cuda_available = torch.cuda.is_available()

    env_details: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "torch_version": torch_version,
        "cuda_available": cuda_available,
    }

    if cuda_available:
        device_name = torch.cuda.get_device_name(0)
        cuda_version = torch.version.cuda
        device = torch.device("cuda")
        env_details["device_name"] = device_name
        env_details["cuda_version"] = cuda_version
        env_details["device"] = "cuda"
        logger.info(f"Compute Device: CUDA ({device_name}, CUDA {cuda_version})")
    else:
        # Determine host CPU thread count for intra-op parallelism
        num_threads = min(8, os.cpu_count() or 4)
        torch.set_num_threads(num_threads)
        device = torch.device("cpu")
        env_details["device_name"] = "Host CPU"
        env_details["cuda_version"] = None
        env_details["device"] = "cpu"
        env_details["num_threads"] = num_threads
        logger.info(f"Compute Device: CPU (intra-op threads={num_threads})")

    return device, env_details


class CommentDataset(Dataset):
    """
    Dataset for Vietnamese Social Media Comments:
    1. Applies deterministic PyVi word segmentation to raw comments.
    2. Tokenizes using PhoBERT fast BPE subword tokenizer.
    """

    def __init__(
        self,
        comments: List[str],
        labels: List[int],
        tokenizer: AutoTokenizer,
        max_length: int = 64,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.labels = labels

        # Pre-segment comments deterministically once using PyVi
        logger.info(f"Applying PyVi word segmentation to {len(comments)} comments...")
        self.segmented_texts = [segment_vietnamese(c) for c in comments]

        # Tokenize with truncation to max_length (audited empirical max is 25 subwords)
        logger.info(f"Tokenizing {len(comments)} segmented comments (max_length={max_length})...")
        self.encodings = self.tokenizer(
            self.segmented_texts,
            truncation=True,
            max_length=self.max_length,
            padding=False,  # dynamically padded per batch by DataCollator
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }
        return item


def train_phobert(
    config: Config,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    device: torch.device,
) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer, List[Dict[str, Any]], Dict[str, Any]]:
    """
    Execute bounded PhoBERT fine-tuning on Train partition, selecting checkpoint
    strictly on Validation Macro F1.
    """
    logger.info(f"Initializing PhoBERT tokenizer and model from: {config.phobert_checkpoint}...")
    tokenizer = AutoTokenizer.from_pretrained(config.phobert_checkpoint, use_fast=False)

    model_config = AutoConfig.from_pretrained(
        config.phobert_checkpoint,
        num_labels=config.num_classes,
        id2label=config.id2label,
        label2id=config.label2id,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        config.phobert_checkpoint,
        config=model_config,
    )
    model.to(device)

    # Encode labels using config.label2id
    train_labels = [config.label2id[l] for l in train_df["label"]]
    val_labels = [config.label2id[l] for l in val_df["label"]]

    train_dataset = CommentDataset(
        comments=train_df["comment"].tolist(),
        labels=train_labels,
        tokenizer=tokenizer,
        max_length=config.max_length,
    )
    val_dataset = CommentDataset(
        comments=val_df["comment"].tolist(),
        labels=val_labels,
        tokenizer=tokenizer,
        max_length=config.max_length,
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=data_collator,
        generator=torch.Generator().manual_seed(config.seed),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size * 2,
        shuffle=False,
        collate_fn=data_collator,
    )

    # Optimizer and Scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    total_training_steps = len(train_loader) * config.num_epochs
    warmup_steps = int(total_training_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    logger.info(
        f"Training Setup: {config.num_epochs} epochs, batch_size={config.batch_size}, "
        f"total_steps={total_training_steps}, warmup_steps={warmup_steps}, lr={config.learning_rate}"
    )

    # Best model tracking
    best_macro_f1 = -1.0
    best_epoch = -1
    best_model_dir = config.model_dir / "phobert_best"
    best_model_dir.mkdir(parents=True, exist_ok=True)
    training_history: List[Dict[str, Any]] = []

    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, config.num_epochs + 1):
        epoch_start_time = time.time()
        model.train()
        total_train_loss = 0.0

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        # Validation Evaluation (inference only)
        model.eval()
        total_val_loss = 0.0
        val_preds_list: List[int] = []
        val_labels_list: List[int] = []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                total_val_loss += outputs.loss.item()

                logits = outputs.logits
                preds = torch.argmax(logits, dim=-1).cpu().tolist()
                val_preds_list.extend(preds)
                val_labels_list.extend(labels.cpu().tolist())

        avg_val_loss = total_val_loss / len(val_loader)
        val_accuracy = float(accuracy_score(val_labels_list, val_preds_list))
        val_macro_f1 = float(f1_score(val_labels_list, val_preds_list, average="macro"))
        val_weighted_f1 = float(f1_score(val_labels_list, val_preds_list, average="weighted"))
        epoch_duration = round(time.time() - epoch_start_time, 2)

        history_entry = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(avg_val_loss, 4),
            "val_accuracy": round(val_accuracy, 4),
            "val_macro_f1": round(val_macro_f1, 4),
            "val_weighted_f1": round(val_weighted_f1, 4),
            "duration_seconds": epoch_duration,
        }
        training_history.append(history_entry)

        logger.info(
            f"Epoch {epoch}/{config.num_epochs} ({epoch_duration}s) — "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f} | Val Macro F1: {val_macro_f1:.4f}"
        )

        # Checkpoint selection strictly on Validation Macro F1
        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            best_epoch = epoch
            logger.info(
                f"--> New best checkpoint at epoch {epoch} (Val Macro F1 = {val_macro_f1:.4f}). "
                f"Saving local weights to {best_model_dir}..."
            )
            model.save_pretrained(best_model_dir)
            tokenizer.save_pretrained(best_model_dir)

    logger.info(
        f"Training completed. Best Validation Macro F1: {best_macro_f1:.4f} at epoch {best_epoch}."
    )

    # Reload best checkpoint for final evaluation
    logger.info(f"Loading best checkpoint from: {best_model_dir}...")
    best_model = AutoModelForSequenceClassification.from_pretrained(best_model_dir)
    best_model.to(device)

    summary_info = {
        "best_epoch": best_epoch,
        "best_macro_f1": round(best_macro_f1, 4),
        "total_epochs": config.num_epochs,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "max_length": config.max_length,
        "weight_decay": config.weight_decay,
        "warmup_ratio": config.warmup_ratio,
        "best_model_local_path": "artifacts/model/phobert_best",
    }

    return best_model, tokenizer, training_history, summary_info


def evaluate_phobert_validation(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    val_df: pd.DataFrame,
    config: Config,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Perform rigorous evaluation of best PhoBERT checkpoint on 735-row Validation set:
    - Enforce sample-level invariant: argmax(probabilities) == decoded prediction.
    - Assert decoded labels strictly in project 4-class labels.
    - Compute comprehensive classification report, raw and normalized confusion matrices.
    """
    logger.info("Evaluating optimal PhoBERT checkpoint on 735-row Validation set...")
    model.eval()

    val_labels = [config.label2id[l] for l in val_df["label"]]
    val_dataset = CommentDataset(
        comments=val_df["comment"].tolist(),
        labels=val_labels,
        tokenizer=tokenizer,
        max_length=config.max_length,
    )
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True)
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size * 2,
        shuffle=False,
        collate_fn=data_collator,
    )

    all_logits_list: List[torch.Tensor] = []
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            all_logits_list.append(outputs.logits.cpu())

    all_logits = torch.cat(all_logits_list, dim=0)
    all_probs = torch.softmax(all_logits, dim=-1).numpy()
    pred_indices = np.argmax(all_probs, axis=-1).tolist()

    # Map indices to string labels
    y_true = val_df["label"].tolist()
    y_pred = [config.id2label[idx] for idx in pred_indices]

    # Invariant Verification across all 735 samples
    assert len(y_pred) == CANONICAL_VAL_ROWS, (
        f"Validation sample count mismatch: {len(y_pred)} vs {CANONICAL_VAL_ROWS}"
    )

    for i in range(len(y_pred)):
        p_row = all_probs[i]
        # Probability sum ~ 1.0
        assert abs(float(np.sum(p_row)) - 1.0) < 1e-4, (
            f"Sample {i} probabilities do not sum to 1.0: {np.sum(p_row)}"
        )
        # Argmax matches decoded prediction
        argmax_idx = int(np.argmax(p_row))
        argmax_label = config.id2label[argmax_idx]
        assert argmax_label == y_pred[i], (
            f"Sample {i} argmax label '{argmax_label}' != decoded prediction '{y_pred[i]}'"
        )
        # Decoded label must be one of the 4 project labels
        assert y_pred[i] in config.labels, (
            f"Sample {i} decoded label '{y_pred[i]}' not in config.labels!"
        )

    # Core Metrics
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    macro_precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))

    # Per-class classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=config.labels,
        output_dict=True,
        zero_division=0,
    )

    per_class_metrics = {}
    total_val_support = 0
    for label in config.labels:
        cls_data = report[label]
        per_class_metrics[label] = {
            "precision": round(float(cls_data["precision"]), 4),
            "recall": round(float(cls_data["recall"]), 4),
            "f1_score": round(float(cls_data["f1-score"]), 4),
            "support": int(cls_data["support"]),
        }
        total_val_support += int(cls_data["support"])

    assert total_val_support == CANONICAL_VAL_ROWS, (
        f"Validation support total mismatch: {total_val_support} vs {CANONICAL_VAL_ROWS}"
    )

    # Confusion Matrices
    cm_raw = confusion_matrix(y_true, y_pred, labels=config.labels)
    cm_norm = confusion_matrix(y_true, y_pred, labels=config.labels, normalize="true")

    assert int(np.sum(cm_raw)) == CANONICAL_VAL_ROWS, (
        f"Confusion matrix sum mismatch: {np.sum(cm_raw)} vs {CANONICAL_VAL_ROWS}"
    )

    logger.info(
        f"PhoBERT Validation Metrics: Accuracy = {accuracy * 100:.2f}%, "
        f"Macro F1 = {macro_f1:.4f}, Weighted F1 = {weighted_f1:.4f} "
        f"(100% of 735 predictions verified against invariants)"
    )

    return {
        "overall": {
            "accuracy": round(accuracy, 4),
            "macro_f1": round(macro_f1, 4),
            "macro_f1_raw": macro_f1,
            "macro_precision": round(macro_precision, 4),
            "macro_recall": round(macro_recall, 4),
            "weighted_f1": round(weighted_f1, 4),
            "val_total_support": total_val_support,
        },
        "per_class": per_class_metrics,
        "confusion_matrix_raw": cm_raw.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 4).tolist(),
        "y_pred": y_pred,
        "y_prob": all_probs.tolist(),
    }


def perform_phobert_error_analysis(
    val_df: pd.DataFrame,
    y_pred: List[str],
    config: Config,
) -> Dict[str, Any]:
    """Detailed error analysis across linguistic phenomena and representative failure cases."""
    logger.info("Performing qualitative error analysis for PhoBERT validation results...")

    val_df_analysis = val_df.copy().reset_index(drop=True)
    val_df_analysis["pred_label"] = y_pred
    val_df_analysis["is_error"] = val_df_analysis["label"] != val_df_analysis["pred_label"]

    total_samples = len(val_df_analysis)
    total_errors = int(val_df_analysis["is_error"].sum())
    overall_error_rate = round(total_errors / total_samples, 4)

    # 1. Confusion Pairs
    errors_df = val_df_analysis[val_df_analysis["is_error"]].copy()
    confusion_pairs = (
        errors_df.groupby(["label", "pred_label"])
        .size()
        .reset_index(name="count")
        .sort_values(by="count", ascending=False)
    )

    top_confusion_pairs: List[Dict[str, Any]] = []
    for _, row in confusion_pairs.iterrows():
        top_confusion_pairs.append({
            "true_label": row["label"],
            "pred_label": row["pred_label"],
            "count": int(row["count"]),
            "pct_of_all_errors": round(int(row["count"]) / total_errors * 100, 2),
        })

    # 2. Slice Analysis by Linguistic Phenomena
    phenomena_rows: List[Dict[str, Any]] = []
    for comment in val_df_analysis["comment"]:
        phenomena_rows.append(detect_linguistic_phenomena(comment))
    phenomena_df = pd.DataFrame(phenomena_rows)
    val_merged = pd.concat([val_df_analysis, phenomena_df], axis=1)

    phenomena_keys = [
        ("has_slang", "Slang / Abbreviations"),
        ("has_no_diacritics", "Non-Diacritic Text"),
        ("has_emoji", "Contains Emojis"),
        ("has_profanity", "Contains Profanity"),
        ("is_short", "Short Comments (<= 3 words)"),
        ("is_all_caps", "All Caps Text"),
    ]

    phenomena_error_rates = {}
    for col, display_name in phenomena_keys:
        subset = val_merged[val_merged[col] == True]
        if len(subset) > 0:
            err_count = int(subset["is_error"].sum())
            err_rate = round(err_count / len(subset), 4)
            phenomena_error_rates[display_name] = {
                "total_in_slice": len(subset),
                "errors_in_slice": err_count,
                "slice_error_rate": err_rate,
            }

    return {
        "total_validation_samples": total_samples,
        "total_errors": total_errors,
        "overall_error_rate": overall_error_rate,
        "top_confusion_pairs": top_confusion_pairs,
        "phenomena_error_rates": phenomena_error_rates,
    }


def generate_phobert_figures(
    cm_raw: List[List[int]],
    cm_norm: List[List[float]],
    training_history: List[Dict[str, Any]],
    phobert_metrics: Dict[str, Any],
    labels: List[str],
    figures_dir: Path,
) -> List[Path]:
    """Generate high-resolution publication figures for PhoBERT validation performance."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated_figures: List[Path] = []

    # 1. Dual Confusion Matrix Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.heatmap(
        cm_raw,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=axes[0],
    )
    axes[0].set_title("Validation Confusion Matrix (Raw Counts)\nTotal = 735 samples", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Predicted Label", fontsize=11)
    axes[0].set_ylabel("True Label", fontsize=11)

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2%",
        cmap="Purples",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=axes[1],
    )
    axes[1].set_title("Validation Confusion Matrix (Normalized by True Class)\nRow-sum = 100%", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Predicted Label", fontsize=11)
    axes[1].set_ylabel("True Label", fontsize=11)

    plt.suptitle("PhoBERT (vinai/phobert-base-v2) — Validation Confusion Matrices", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    cm_path = figures_dir / "phobert_confusion_matrix.png"
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()
    generated_figures.append(cm_path)
    logger.info(f"Saved: {cm_path}")

    # 2. Training Curves Plot (Loss and Macro F1 over epochs)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = [h["epoch"] for h in training_history]
    train_losses = [h["train_loss"] for h in training_history]
    val_losses = [h["val_loss"] for h in training_history]
    val_macro_f1s = [h["val_macro_f1"] for h in training_history]
    val_accuracies = [h["val_accuracy"] for h in training_history]

    axes[0].plot(epochs, train_losses, "o-", color="#2b5c8f", label="Train Loss", linewidth=2)
    axes[0].plot(epochs, val_losses, "s--", color="#d9534f", label="Val Loss", linewidth=2)
    axes[0].set_title("Cross-Entropy Loss Progression Across Epochs", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Loss", fontsize=11)
    axes[0].set_xticks(epochs)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend()

    axes[1].plot(epochs, val_macro_f1s, "o-", color="#6a3d9a", label="Val Macro F1", linewidth=2)
    axes[1].plot(epochs, val_accuracies, "s--", color="#33a02c", label="Val Accuracy", linewidth=2)
    axes[1].axhline(BASELINE_VAL_MACRO_F1, color="#e31a1c", linestyle=":", linewidth=1.5, label=f"Baseline Macro F1 ({BASELINE_VAL_MACRO_F1})")
    axes[1].set_title("Validation Macro F1 & Accuracy Across Epochs", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Score", fontsize=11)
    axes[1].set_xticks(epochs)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(loc="lower right")

    plt.suptitle("PhoBERT Fine-Tuning Dynamics & Validation Convergence", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    curves_path = figures_dir / "phobert_training_curves.png"
    plt.savefig(curves_path, dpi=300, bbox_inches="tight")
    plt.close()
    generated_figures.append(curves_path)
    logger.info(f"Saved: {curves_path}")

    # 3. PhoBERT vs Classical Baseline Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(labels) + 1)
    width = 0.35

    # Frozen baseline per-class F1
    baseline_f1s = [0.7752, 0.7723, 0.7632, 0.8460, BASELINE_VAL_MACRO_F1]
    phobert_f1s = [
        phobert_metrics["per_class"][lbl]["f1_score"] for lbl in labels
    ] + [phobert_metrics["overall"]["macro_f1"]]

    labels_with_macro = labels + ["Macro F1"]

    rects1 = ax.bar(x - width / 2, baseline_f1s, width, label="Baseline (TF-IDF + LR)", color="#3470a3", alpha=0.85, edgecolor="black")
    rects2 = ax.bar(x + width / 2, phobert_f1s, width, label="PhoBERT (phobert-base-v2)", color="#6a3d9a", alpha=0.85, edgecolor="black")

    ax.set_ylabel("F1 Score", fontsize=11)
    ax.set_title("Validation Benchmark Comparison: Classical Baseline vs. PhoBERT", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_with_macro, fontsize=10, fontweight="bold")
    ax.set_ylim(0.65, 0.95)
    ax.legend(loc="lower right")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.4f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    comp_path = figures_dir / "phobert_vs_baseline.png"
    plt.savefig(comp_path, dpi=300, bbox_inches="tight")
    plt.close()
    generated_figures.append(comp_path)
    logger.info(f"Saved: {comp_path}")

    return generated_figures


def run_phobert_pipeline(config: Config = default_config) -> Dict[str, Any]:
    """Execute complete deterministic PhoBERT training and validation benchmarking pipeline."""
    set_seed(config.seed)

    # 1. Environment & Hardware Detection
    device, env_details = inspect_execution_environment()

    # 2. Reconstruct and verify canonical split
    train_df, val_df, manifest = verify_and_load_split(config)

    # 3. Train PhoBERT model
    best_model, tokenizer, training_history, run_summary = train_phobert(
        config=config,
        train_df=train_df,
        val_df=val_df,
        device=device,
    )

    # 4. Evaluate optimal checkpoint on Validation partition
    val_results = evaluate_phobert_validation(
        model=best_model,
        tokenizer=tokenizer,
        val_df=val_df,
        config=config,
        device=device,
    )

    # 5. Error analysis
    error_analysis = perform_phobert_error_analysis(
        val_df=val_df,
        y_pred=val_results["y_pred"],
        config=config,
    )

    # 6. Save figures
    figure_paths = generate_phobert_figures(
        cm_raw=val_results["confusion_matrix_raw"],
        cm_norm=val_results["confusion_matrix_normalized"],
        training_history=training_history,
        phobert_metrics=val_results,
        labels=config.labels,
        figures_dir=config.figures_dir,
    )

    # 7. Save Machine-Readable Artifacts
    # Training history
    history_path = config.metrics_dir / "phobert_training_history.json"
    save_json({"training_history": training_history, "summary": run_summary}, history_path)
    logger.info(f"Saved: {history_path}")

    # Validation errors
    errors_path = config.metrics_dir / "phobert_validation_errors.json"
    save_json(error_analysis, errors_path)
    logger.info(f"Saved: {errors_path}")

    # Baseline comparison metrics
    delta_macro_f1 = round(val_results["overall"]["macro_f1"] - BASELINE_VAL_MACRO_F1, 4)
    delta_accuracy = round(val_results["overall"]["accuracy"] - BASELINE_VAL_ACCURACY, 4)

    try:
        transformers_ver = importlib.metadata.version("transformers")
    except Exception:
        transformers_ver = "unknown"

    comprehensive_metrics = {
        "phase": "vn-social-005",
        "model_type": "vinai/phobert-base-v2 (Sequence Classification)",
        "input_features": ["comment (PyVi segmented text)"],
        "target": "label (4-class sentiment)",
        "split_provenance": {
            "canonical_split_fingerprint": CANONICAL_SPLIT_FINGERPRINT,
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows_sealed": CANONICAL_TEST_ROWS,
            "seed": config.seed,
        },
        "hyperparameters": {
            "checkpoint": config.phobert_checkpoint,
            "max_length": config.max_length,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "num_epochs": config.num_epochs,
            "warmup_ratio": config.warmup_ratio,
            "weight_decay": config.weight_decay,
            "seed": config.seed,
            "best_epoch": run_summary["best_epoch"],
        },
        "validation_metrics": val_results["overall"],
        "per_class_metrics": val_results["per_class"],
        "confusion_matrix_raw": val_results["confusion_matrix_raw"],
        "confusion_matrix_normalized": val_results["confusion_matrix_normalized"],
        "comparison_with_baseline": {
            "baseline_val_macro_f1": BASELINE_VAL_MACRO_F1,
            "baseline_val_accuracy": BASELINE_VAL_ACCURACY,
            "phobert_val_macro_f1": val_results["overall"]["macro_f1"],
            "phobert_val_accuracy": val_results["overall"]["accuracy"],
            "delta_macro_f1": delta_macro_f1,
            "delta_accuracy": delta_accuracy,
            "per_class_delta_f1": {
                "positive": round(val_results["per_class"]["positive"]["f1_score"] - 0.7752, 4),
                "negative": round(val_results["per_class"]["negative"]["f1_score"] - 0.7723, 4),
                "neutral": round(val_results["per_class"]["neutral"]["f1_score"] - 0.7632, 4),
                "toxic": round(val_results["per_class"]["toxic"]["f1_score"] - 0.8460, 4),
            },
        },
        "error_summary": {
            "total_errors": error_analysis["total_errors"],
            "overall_error_rate": error_analysis["overall_error_rate"],
            "top_confusion_pairs": error_analysis["top_confusion_pairs"][:5],
            "phenomena_error_rates": error_analysis["phenomena_error_rates"],
        },
        "system_metadata": {
            "python_version": env_details["python_version"],
            "torch_version": env_details["torch_version"],
            "cuda_available": env_details["cuda_available"],
            "device_used": env_details["device_name"],
            "transformers_version": transformers_ver,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
    }

    metrics_path = config.metrics_dir / "phobert_metrics.json"
    save_json(comprehensive_metrics, metrics_path)
    logger.info(f"Saved: {metrics_path}")

    print("\n" + "=" * 30 + " PHOBERT EXECUTION SUMMARY " + "=" * 30)
    print(f"Split Fingerprint: {CANONICAL_SPLIT_FINGERPRINT}")
    print(f"Train rows: {len(train_df)} | Val rows: {len(val_df)} | Test rows (sealed): {CANONICAL_TEST_ROWS}")
    print(f"Device: {env_details['device_name']} (CUDA available: {env_details['cuda_available']})")
    print(f"Best Checkpoint Epoch: {run_summary['best_epoch']} / {config.num_epochs}")
    print(f"PhoBERT Validation Accuracy: {val_results['overall']['accuracy'] * 100:.2f}% (Baseline: {BASELINE_VAL_ACCURACY * 100:.2f}%)")
    print(f"PhoBERT Validation Macro F1: {val_results['overall']['macro_f1']:.4f} (Baseline: {BASELINE_VAL_MACRO_F1:.4f})")
    print(f"Delta Macro F1 vs Baseline: {'+' if delta_macro_f1 >= 0 else ''}{delta_macro_f1:.4f}")
    print("\nPer-Class Validation Breakdown:")
    for lbl, m in val_results["per_class"].items():
        delta_cls = comprehensive_metrics["comparison_with_baseline"]["per_class_delta_f1"][lbl]
        print(f"  {lbl.ljust(10)}: P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1_score']:.4f}  (delta vs baseline: {'+' if delta_cls >= 0 else ''}{delta_cls:.4f})")
    print("=" * 86 + "\n")

    return comprehensive_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PhoBERT validation experiment.")
    args = parser.parse_args()
    run_phobert_pipeline(experiment_config())
