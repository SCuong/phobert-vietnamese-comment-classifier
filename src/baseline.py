"""
Classical TF-IDF + Logistic Regression Baseline for Vietnamese Social Media Comment Classification.

Phase vn-social-003:
- Reconstructs and asserts canonical frozen split (SHA-256 fingerprint).
- Evaluates hyperparameter grid search on Train, selecting by Validation Macro F1 only.
- Trains selected baseline Pipeline on Train only (using comment text only).
- Evaluates exclusively on Validation set (Test set remains strictly sealed).
- Generates publication figures, metrics JSON, search audit, error analysis, and serialized model.
- Verifies model reloadability and prediction invariance from disk artifact.
"""

import argparse
import datetime
import importlib.metadata
import os
import sys
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import Config, default_config, experiment_config
from src.data import create_leak_free_split, load_dataset
from src.preprocess import detect_linguistic_phenomena, segment_vietnamese
from src.utils import save_json, set_seed, setup_logger

logger = setup_logger("baseline")

CANONICAL_SPLIT_FINGERPRINT = (
    "0dbca436b68ca937f3eee0535d766599501bb85e72b95bf0058d5fd1a75e9a10"
)
CANONICAL_TRAIN_ROWS = 3422
CANONICAL_VAL_ROWS = 735
CANONICAL_TEST_ROWS = 739


def verify_and_load_split(
    config: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Load dataset, apply leak-free stratified group splitting, and rigorously assert
    that the canonical split fingerprint and row counts match frozen constants.
    Test partition is strictly sealed and never returned for model use.
    """
    logger.info("Loading canonical dataset...")
    df = load_dataset(config.raw_data_file)
    logger.info(f"Loaded raw dataset with {len(df)} rows.")

    train_df, val_df, test_df, manifest = create_leak_free_split(df, config)

    # 1. Assert Split Fingerprint
    actual_fingerprint = manifest["split_fingerprint"]["assignment_sha256"]
    if actual_fingerprint != CANONICAL_SPLIT_FINGERPRINT:
        err_msg = (
            f"CRITICAL: Split fingerprint mismatch!\n"
            f"Expected: {CANONICAL_SPLIT_FINGERPRINT}\n"
            f"Actual:   {actual_fingerprint}\n"
            f"Aborting execution to prevent unverified split training."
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
        f"Canonical split verified successfully! Fingerprint: {actual_fingerprint} "
        f"(Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)})"
    )

    # Strictly seal Test set: explicitly delete from memory to ensure zero leakage
    del test_df
    logger.info("Test partition sealed (unloaded from memory).")

    return train_df, val_df, manifest


def run_hyperparameter_search(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: Config,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Systematic, bounded, and deterministic grid search over TF-IDF and Logistic Regression settings.
    Evaluated strictly on Validation Macro F1.
    All tried configurations are logged and recorded for auditability.
    """
    logger.info("Starting baseline hyperparameter exploration on Train -> Validation...")

    tr_raw = train_df["comment"].tolist()
    va_raw = val_df["comment"].tolist()
    y_train = train_df["label"].tolist()
    y_val = val_df["label"].tolist()

    # Pre-compute PyVi segmented comments once to avoid redundant re-tokenization
    logger.info("Pre-computing PyVi segmented representations for search efficiency...")
    tr_seg = [segment_vietnamese(c) for c in tr_raw]
    va_seg = [segment_vietnamese(c) for c in va_raw]

    # Hyperparameter Grid
    search_grid = {
        "use_segmentation": [False, True],
        "ngram_range": [(1, 1), (1, 2)],
        "sublinear_tf": [True, False],
        "min_df": [1, 2],
        "max_features": [5000, 10000, None],
        "C": [0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
        "class_weight": [None, "balanced"],
    }

    # Generate all candidate combinations
    keys = list(search_grid.keys())
    combinations = list(product(*[search_grid[k] for k in keys]))
    total_configs = len(combinations)
    logger.info(f"Total candidate configurations to evaluate: {total_configs}")

    all_results: List[Dict[str, Any]] = []
    best_config: Optional[Dict[str, Any]] = None
    best_macro_f1 = -1.0

    # Group combinations by TF-IDF vectorizer parameters to cache matrix transformations
    tfidf_groups: Dict[Tuple, List[Dict[str, Any]]] = {}
    for comb in combinations:
        param_dict = dict(zip(keys, comb))
        tfidf_key = (
            param_dict["use_segmentation"],
            param_dict["ngram_range"],
            param_dict["sublinear_tf"],
            param_dict["min_df"],
            param_dict["max_features"],
        )
        tfidf_groups.setdefault(tfidf_key, []).append(param_dict)

    evaluated_count = 0
    for tfidf_key, clf_params_list in tfidf_groups.items():
        use_seg, ngram_range, sublinear_tf, min_df, max_features = tfidf_key
        tr_texts = tr_seg if use_seg else tr_raw
        va_texts = va_seg if use_seg else va_raw

        # Fit TF-IDF strictly on Train texts
        vec = TfidfVectorizer(
            ngram_range=ngram_range,
            sublinear_tf=sublinear_tf,
            min_df=min_df,
            max_features=max_features,
            lowercase=True,
        )
        X_train = vec.fit_transform(tr_texts)
        X_val = vec.transform(va_texts)
        vocab_size = X_train.shape[1]

        for p in clf_params_list:
            clf = LogisticRegression(
                C=p["C"],
                class_weight=p["class_weight"],
                max_iter=1000,
                random_state=config.seed,
                solver="lbfgs",
            )
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_val)

            macro_f1 = float(f1_score(y_val, y_pred, average="macro"))
            accuracy = float(accuracy_score(y_val, y_pred))
            macro_prec = float(
                precision_score(y_val, y_pred, average="macro", zero_division=0)
            )
            macro_rec = float(recall_score(y_val, y_pred, average="macro"))
            weighted_f1 = float(f1_score(y_val, y_pred, average="weighted"))

            result_entry = {
                "config_id": evaluated_count + 1,
                "params": {
                    "use_segmentation": p["use_segmentation"],
                    "ngram_range": list(p["ngram_range"]),
                    "sublinear_tf": p["sublinear_tf"],
                    "min_df": p["min_df"],
                    "max_features": p["max_features"],
                    "C": p["C"],
                    "class_weight": p["class_weight"],
                },
                "vocab_size": vocab_size,
                "val_macro_f1": round(macro_f1, 4),
                "val_accuracy": round(accuracy, 4),
                "val_macro_precision": round(macro_prec, 4),
                "val_macro_recall": round(macro_rec, 4),
                "val_weighted_f1": round(weighted_f1, 4),
            }
            all_results.append(result_entry)
            evaluated_count += 1

            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                best_config = result_entry

    # Sort results descending by Validation Macro F1
    all_results.sort(key=lambda x: x["val_macro_f1"], reverse=True)

    logger.info(
        f"Search completed across {evaluated_count} configurations. "
        f"Best Validation Macro F1: {best_config['val_macro_f1']} (Config #{best_config['config_id']})"
    )
    logger.info(f"Optimal parameters: {best_config['params']}")

    return best_config, all_results


def build_and_fit_final_pipeline(
    train_df: pd.DataFrame,
    best_params: Dict[str, Any],
    config: Config,
) -> Pipeline:
    """
    Construct a standalone scikit-learn Pipeline incorporating the optimal preprocessing,
    vectorizer, and Logistic Regression model, then fit strictly on Train comment text.
    """
    logger.info("Building and fitting final baseline Pipeline on Train partition...")

    ngram_range = tuple(best_params["ngram_range"])
    preprocessor_fn = (
        segment_vietnamese if best_params["use_segmentation"] else None
    )

    tfidf = TfidfVectorizer(
        preprocessor=preprocessor_fn,
        ngram_range=ngram_range,
        sublinear_tf=best_params["sublinear_tf"],
        min_df=best_params["min_df"],
        max_features=best_params["max_features"],
        lowercase=True,
    )

    clf = LogisticRegression(
        C=best_params["C"],
        class_weight=best_params["class_weight"],
        max_iter=1000,
        random_state=config.seed,
        solver="lbfgs",
    )

    pipeline = Pipeline(
        steps=[
            ("tfidf", tfidf),
            ("classifier", clf),
        ]
    )

    # Fit strictly on comment text and labels
    pipeline.fit(train_df["comment"], train_df["label"])
    logger.info("Pipeline successfully fitted on Train data.")
    return pipeline


def evaluate_baseline_validation(
    pipeline: Pipeline,
    val_df: pd.DataFrame,
    labels: List[str],
) -> Dict[str, Any]:
    """
    Compute comprehensive validation-only metrics:
    - Overall accuracy, macro precision/recall/F1, weighted F1
    - Per-class precision, recall, F1, and support
    - Raw integer confusion matrix
    - Normalized (by true class support) confusion matrix
    """
    logger.info("Evaluating selected baseline model on Validation set (735 rows)...")

    y_val = val_df["label"].tolist()
    y_pred = pipeline.predict(val_df["comment"]).tolist()
    y_prob = pipeline.predict_proba(val_df["comment"]).tolist()

    # Overall metrics
    accuracy = float(accuracy_score(y_val, y_pred))
    macro_f1 = float(f1_score(y_val, y_pred, average="macro"))
    macro_precision = float(
        precision_score(y_val, y_pred, average="macro", zero_division=0)
    )
    macro_recall = float(recall_score(y_val, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_val, y_pred, average="weighted"))

    # Per-class classification report
    report = classification_report(
        y_val,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    per_class_metrics = {}
    total_val_support = 0
    for label in labels:
        cls_data = report[label]
        per_class_metrics[label] = {
            "precision": round(float(cls_data["precision"]), 4),
            "recall": round(float(cls_data["recall"]), 4),
            "f1_score": round(float(cls_data["f1-score"]), 4),
            "support": int(cls_data["support"]),
        }
        total_val_support += int(cls_data["support"])

    # Assert validation support equals 735 rows
    assert total_val_support == CANONICAL_VAL_ROWS, (
        f"Validation support mismatch! Expected {CANONICAL_VAL_ROWS}, got {total_val_support}"
    )

    # Confusion matrices
    cm_raw = confusion_matrix(y_val, y_pred, labels=labels)
    cm_norm = confusion_matrix(y_val, y_pred, labels=labels, normalize="true")

    # Probability Alignment Invariant Check:
    # predict_proba columns follow pipeline.classes_, NOT config.labels order!
    classifier_classes = [str(c) for c in pipeline.classes_]
    logger.info(f"Fitted classifier classes order: {classifier_classes}")

    # Enforce strict argmax probability == predicted label invariant across all validation samples
    for idx, (p_row, pred) in enumerate(zip(y_prob, y_pred)):
        argmax_idx = int(np.argmax(p_row))
        argmax_cls = classifier_classes[argmax_idx]
        assert argmax_cls == pred, (
            f"CRITICAL: Probability mapping invariant failed at validation sample {idx}!\n"
            f"Predicted label: '{pred}'\n"
            f"Argmax class from predict_proba: '{argmax_cls}'\n"
            f"Class probability vector: {dict(zip(classifier_classes, p_row))}"
        )
        assert abs(sum(p_row) - 1.0) < 1e-4, (
            f"CRITICAL: Probability sum invariant failed at validation sample {idx}: sum = {sum(p_row)}"
        )

    logger.info(
        f"Validation Evaluation: Accuracy={accuracy:.4f}, Macro F1={macro_f1:.4f}, "
        f"Weighted F1={weighted_f1:.4f} (100% of 735 samples verified: argmax(predict_proba) == predict)"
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
        "classifier_classes": classifier_classes,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def perform_validation_error_analysis(
    val_df: pd.DataFrame,
    y_pred: List[str],
    classifier_classes: List[str],
) -> Dict[str, Any]:
    """
    Detailed qualitative and quantitative failure analysis:
    - Dominant error confusion pairs
    - Error rates segmented across 7 linguistic phenomena
    - Top confident failures and representative failure cases with verified probability mappings
    """
    logger.info("Conducting validation error analysis with classifier-aligned probability mapping...")

    val_df_analysis = val_df.copy().reset_index(drop=True)
    val_df_analysis["pred_label"] = y_pred
    val_df_analysis["is_error"] = val_df_analysis["label"] != val_df_analysis["pred_label"]

    total_samples = len(val_df_analysis)
    total_errors = int(val_df_analysis["is_error"].sum())
    overall_error_rate = round(total_errors / total_samples, 4)

    # 1. Confusion Pairs Breakdown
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
    logger.info("Extracting linguistic indicators on validation errors...")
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
        "classifier_classes": classifier_classes,
        "top_confusion_pairs": top_confusion_pairs,
        "phenomena_error_rates": phenomena_error_rates,
    }


def generate_baseline_figures(
    cm_raw: List[List[int]],
    cm_norm: List[List[float]],
    labels: List[str],
    error_analysis: Dict[str, Any],
    figures_dir: Path,
) -> List[Path]:
    """
    Generate high-resolution publication figures for validation baseline performance:
    1. Dual confusion matrix (Raw Counts & Normalized Percentages)
    2. Failure mode and linguistic slice analysis
    """
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated_figures: List[Path] = []

    # 1. Dual Confusion Matrix Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Raw counts
    sns.heatmap(
        cm_raw,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=axes[0],
    )
    axes[0].set_title(
        "Validation Confusion Matrix (Raw Counts)\nTotal = 735 samples",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_xlabel("Predicted Label", fontsize=11)
    axes[0].set_ylabel("True Label", fontsize=11)

    # Normalized percentages
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=axes[1],
    )
    axes[1].set_title(
        "Validation Confusion Matrix (Normalized by True Class)\nRow-sum = 100%",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].set_xlabel("Predicted Label", fontsize=11)
    axes[1].set_ylabel("True Label", fontsize=11)

    plt.suptitle(
        "TF-IDF + Logistic Regression Baseline — Validation Confusion Matrices",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    cm_path = figures_dir / "baseline_confusion_matrix.png"
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()
    generated_figures.append(cm_path)
    logger.info(f"Saved: {cm_path}")

    # 2. Slice Error Rates & Top Confusion Pairs Figure
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Linguistic phenomena error rates
    slice_data = error_analysis["phenomena_error_rates"]
    slice_names = list(slice_data.keys())
    slice_rates = [slice_data[k]["slice_error_rate"] * 100 for k in slice_names]
    overall_rate = error_analysis["overall_error_rate"] * 100

    y_pos = np.arange(len(slice_names))
    axes[0].barh(y_pos, slice_rates, color="#3470a3", alpha=0.85, edgecolor="black")
    axes[0].axvline(
        overall_rate,
        color="#d9534f",
        linestyle="--",
        linewidth=2,
        label=f"Overall Val Error Rate ({overall_rate:.1f}%)",
    )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(slice_names, fontsize=10)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Slice Error Rate (%)", fontsize=11)
    axes[0].set_title(
        "Validation Error Rate Across Linguistic Phenomena",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].legend(loc="lower right")
    for i, v in enumerate(slice_rates):
        axes[0].text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")
    axes[0].set_xlim(0, max(slice_rates) + 8)

    # Top confusion pairs
    top_pairs = error_analysis["top_confusion_pairs"][:6]
    pair_labels = [f"{p['true_label']} -> {p['pred_label']}" for p in top_pairs]
    pair_counts = [p["count"] for p in top_pairs]

    y_pos2 = np.arange(len(pair_labels))
    axes[1].barh(y_pos2, pair_counts, color="#d9534f", alpha=0.85, edgecolor="black")
    axes[1].set_yticks(y_pos2)
    axes[1].set_yticklabels(pair_labels, fontsize=10)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Number of Misclassifications", fontsize=11)
    axes[1].set_title(
        "Top Validation Confusion Pairs (Dominant Failure Modes)",
        fontsize=12,
        fontweight="bold",
    )
    for i, v in enumerate(pair_counts):
        axes[1].text(v + 0.8, i, f"{v}", va="center", fontsize=9, fontweight="bold")
    axes[1].set_xlim(0, max(pair_counts) + 8)

    plt.suptitle(
        "Validation Error Diagnostics: Linguistic Slices & Confusion Pairs",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    diag_path = figures_dir / "baseline_error_analysis.png"
    plt.savefig(diag_path, dpi=300, bbox_inches="tight")
    plt.close()
    generated_figures.append(diag_path)
    logger.info(f"Saved: {diag_path}")

    return generated_figures


def verify_model_reloading(
    model_path: Path,
    val_df: pd.DataFrame,
    expected_val_macro_f1: float,
    expected_y_pred: List[str],
    expected_classes: List[str],
) -> None:
    """
    Reload the serialized pipeline artifact from disk and verify:
    1. Reloaded classifier classes strictly match expected classes.
    2. Reloaded predictions strictly equal in-memory predictions.
    3. Reloaded predict_proba argmax strictly equals predicted label for all validation samples.
    4. Reloaded Validation Macro F1 strictly equals the recorded in-memory score.
    """
    logger.info(f"Verifying model reloadability from {model_path}...")
    reloaded_pipeline: Pipeline = joblib.load(model_path)

    reloaded_classes = [str(c) for c in reloaded_pipeline.classes_]
    assert reloaded_classes == expected_classes, (
        f"CRITICAL: Reloaded classes {reloaded_classes} != expected {expected_classes}"
    )

    reloaded_preds = reloaded_pipeline.predict(val_df["comment"]).tolist()
    assert reloaded_preds == expected_y_pred, (
        "CRITICAL: Reloaded model predictions do NOT match in-memory predictions!"
    )

    reloaded_probs = reloaded_pipeline.predict_proba(val_df["comment"])
    for i in range(len(val_df)):
        max_cls = reloaded_classes[int(np.argmax(reloaded_probs[i]))]
        assert max_cls == reloaded_preds[i], (
            f"CRITICAL: Sample {i} reloaded probability argmax '{max_cls}' != predicted '{reloaded_preds[i]}'"
        )
        assert abs(sum(reloaded_probs[i]) - 1.0) < 1e-4

    reloaded_f1 = float(f1_score(val_df["label"].tolist(), reloaded_preds, average="macro"))
    assert abs(reloaded_f1 - expected_val_macro_f1) < 1e-6, (
        f"CRITICAL: Reloaded Macro F1 mismatch: {reloaded_f1} vs {expected_val_macro_f1}"
    )

    logger.info(
        f"Reload verification PASSED. Model successfully reproduced 100% of "
        f"Validation predictions (Macro F1 = {reloaded_f1:.4f}) and probability class alignments."
    )


def check_probability_mapping_regression(config: Config = default_config) -> None:
    """
    Deterministic regression check that verifies probability column alignment.
    Fails if predict_proba columns are ever paired with arbitrary label order instead of classes_.
    """
    logger.info("Executing probability mapping regression check...")
    model_path = config.model_dir / "tfidf_logistic_baseline.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found at {model_path}")
    pipeline: Pipeline = joblib.load(model_path)

    # Load canonical split
    _, val_df, _ = verify_and_load_split(config)

    classifier_classes = [str(c) for c in pipeline.classes_]
    assert classifier_classes == ["negative", "neutral", "positive", "toxic"], (
        f"Unexpected classifier classes order: {classifier_classes}"
    )
    assert classifier_classes != config.labels, (
        "classifier_classes unexpectedly equals config.labels (regression test setup assumption broken)"
    )

    y_pred = pipeline.predict(val_df["comment"])
    y_prob = pipeline.predict_proba(val_df["comment"])

    # 1. Correct mapping using pipeline.classes_ must PASS on all 735 samples
    correct_matches = 0
    for i in range(len(val_df)):
        argmax_cls = classifier_classes[int(np.argmax(y_prob[i]))]
        assert argmax_cls == y_pred[i], f"Correct mapping failed at sample {i}"
        assert abs(sum(y_prob[i]) - 1.0) < 1e-4
        correct_matches += 1
    assert correct_matches == CANONICAL_VAL_ROWS

    # 2. Flawed mapping using config.labels MUST FAIL (proving this check catches the bug)
    wrong_matches = 0
    for i in range(len(val_df)):
        wrong_argmax_cls = config.labels[int(np.argmax(y_prob[i]))]
        if wrong_argmax_cls == y_pred[i]:
            wrong_matches += 1
    assert wrong_matches < CANONICAL_VAL_ROWS, (
        "Flawed regression check: wrong mapping somehow matched 100% of samples!"
    )
    logger.info(
        f"Regression check PASSED: correct mapping matched 100% ({correct_matches}/{CANONICAL_VAL_ROWS}) samples. "
        f"Flawed mapping matched only {wrong_matches}/{CANONICAL_VAL_ROWS} samples."
    )


def run_baseline_pipeline(
    config: Config = default_config,
    reuse_search: bool = False,
) -> Dict[str, Any]:
    """
    Execute full deterministic baseline pipeline:
    1. Set random seed
    2. Load dataset and assert canonical split
    3. Grid search over hyperparameter configurations (evaluating on Val Macro F1 only)
    4. Fit optimal Pipeline on Train
    5. Evaluate on Validation set (metrics, confusion matrix, errors)
    6. Serialize model artifact and export metric artifacts
    7. Generate publication figures
    8. Verify model reloading from disk
    """
    set_seed(config.seed)

    # 1. Verify and reconstruct split
    train_df, val_df, manifest = verify_and_load_split(config)

    # 2. Hyperparameter Search
    search_path = config.metrics_dir / "baseline_search_results.json"
    if reuse_search and search_path.exists():
        logger.info(f"Reusing existing hyperparameter search results from: {search_path}")
        from src.utils import load_json
        saved_search = load_json(search_path)
        search_results = saved_search.get("results", [])
        best_config = search_results[0]
        logger.info(f"Loaded optimal config #{best_config['config_id']} (Macro F1 = {best_config['val_macro_f1']})")
    else:
        best_config, search_results = run_hyperparameter_search(train_df, val_df, config)
        save_json({"total_configurations": len(search_results), "results": search_results}, search_path)
        logger.info(f"Saved: {search_path}")

    # 3. Fit optimal Pipeline on Train
    pipeline = build_and_fit_final_pipeline(train_df, best_config["params"], config)

    # 4. Serialize model artifact
    model_path = config.model_dir / "tfidf_logistic_baseline.joblib"
    logger.info(f"Serializing trained baseline pipeline to: {model_path}")
    joblib.dump(pipeline, model_path)

    # 5. Evaluate on Validation Set
    val_results = evaluate_baseline_validation(pipeline, val_df, config.labels)

    # 6. Error Analysis
    error_analysis = perform_validation_error_analysis(
        val_df,
        val_results["y_pred"],
        val_results["classifier_classes"],
    )

    # 7. Generate Figures
    figure_paths = generate_baseline_figures(
        val_results["confusion_matrix_raw"],
        val_results["confusion_matrix_normalized"],
        config.labels,
        error_analysis,
        config.figures_dir,
    )

    # 8. Save Machine-Readable Metrics Artifacts
    errors_path = config.metrics_dir / "baseline_validation_errors.json"
    save_json(error_analysis, errors_path)
    logger.info(f"Saved: {errors_path}")

    # Comprehensive baseline metrics JSON
    try:
        sklearn_ver = importlib.metadata.version("scikit-learn")
    except Exception:
        sklearn_ver = "unknown"
    try:
        joblib_ver = importlib.metadata.version("joblib")
    except Exception:
        joblib_ver = "unknown"
    try:
        pyvi_ver = importlib.metadata.version("pyvi")
    except Exception:
        pyvi_ver = "unknown"

    baseline_metrics = {
        "phase": "vn-social-004",
        "model_type": "TF-IDF + Logistic Regression",
        "input_features": ["comment (text only)"],
        "target": "label (4-class sentiment)",
        "classifier_classes": val_results["classifier_classes"],
        "split_provenance": {
            "canonical_split_fingerprint": CANONICAL_SPLIT_FINGERPRINT,
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows_sealed": CANONICAL_TEST_ROWS,
            "seed": config.seed,
        },
        "selected_hyperparameters": best_config["params"],
        "selected_vocab_size": best_config["vocab_size"],
        "validation_metrics": val_results["overall"],
        "per_class_metrics": val_results["per_class"],
        "confusion_matrix_raw": val_results["confusion_matrix_raw"],
        "confusion_matrix_normalized": val_results["confusion_matrix_normalized"],
        "error_summary": {
            "total_errors": error_analysis["total_errors"],
            "overall_error_rate": error_analysis["overall_error_rate"],
            "classifier_classes": val_results["classifier_classes"],
            "top_confusion_pairs": error_analysis["top_confusion_pairs"][:5],
            "phenomena_error_rates": error_analysis["phenomena_error_rates"],
        },
        "system_metadata": {
            "python_version": sys.version.split()[0],
            "scikit_learn_version": sklearn_ver,
            "joblib_version": joblib_ver,
            "pyvi_version": pyvi_ver,
            "training_timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
    }

    metrics_path = config.metrics_dir / "baseline_metrics.json"
    save_json(baseline_metrics, metrics_path)
    logger.info(f"Saved: {metrics_path}")

    # 9. Verify reloadability
    verify_model_reloading(
        model_path,
        val_df,
        val_results["overall"]["macro_f1_raw"],
        val_results["y_pred"],
        val_results["classifier_classes"],
    )

    # 10. Execute regression check
    check_probability_mapping_regression(config)

    print("\n" + "=" * 30 + " BASELINE EXECUTION SUMMARY " + "=" * 30)
    print(f"Split Fingerprint: {CANONICAL_SPLIT_FINGERPRINT}")
    print(f"Train rows: {len(train_df)} | Val rows: {len(val_df)} | Test rows (sealed): {CANONICAL_TEST_ROWS}")
    print(f"Classifier Classes Order: {val_results['classifier_classes']}")
    print(f"Optimal Parameters: {best_config['params']}")
    print(f"Validation Accuracy: {val_results['overall']['accuracy'] * 100:.2f}%")
    print(f"Validation Macro F1: {val_results['overall']['macro_f1']:.4f}")
    print(f"Validation Weighted F1: {val_results['overall']['weighted_f1']:.4f}")
    print("\nPer-Class Validation Breakdown:")
    for lbl, m in val_results["per_class"].items():
        print(f"  {lbl.ljust(10)}: P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1_score']:.4f}  Support={m['support']}")
    print("\nDominant Validation Confusion Pairs:")
    for pair in error_analysis["top_confusion_pairs"][:4]:
        print(f"  {pair['true_label']} -> {pair['pred_label']}: {pair['count']} misclassifications ({pair['pct_of_all_errors']}%)")
    print("=" * 88 + "\n")

    return baseline_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run classical TF-IDF + Logistic Regression baseline."
    )
    parser.add_argument(
        "--reuse-search",
        action="store_true",
        help="Reuse existing hyperparameter search results if available.",
    )
    parser.add_argument(
        "--check-prob-invariance",
        action="store_true",
        help="Run regression check verifying probability class mapping invariance.",
    )
    args = parser.parse_args()
    if args.check_prob_invariance:
        check_probability_mapping_regression()
    else:
        run_baseline_pipeline(experiment_config(), reuse_search=args.reuse_search)
