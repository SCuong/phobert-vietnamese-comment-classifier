"""Train and evaluate a new authorized corpus without opening the historical split."""

import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import sys

import joblib
import pandas as pd
import torch

from src.baseline import build_and_fit_final_pipeline
from src.config import experiment_config
from src.evaluate import compute_mcnemar_test, evaluate_baseline_test, evaluate_phobert_test
from src.partition_audit import PARTITIONS, preassigned_partitions
from src.phobert import train_phobert
from src.preprocess import normalize_text_for_dedup
from src.utils import save_json, set_seed


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare_partitions(corpus, labels):
    rows = pd.read_csv(corpus, encoding="utf-8", dtype=str, keep_default_na=False)
    required = {"comment", "label", "split"}
    if not required.issubset(rows.columns):
        raise ValueError("The CSV must contain comment, label and split.")
    comments = rows["comment"].map(normalize_text_for_dedup)
    if comments.eq("").any() or not rows["label"].isin(labels).all():
        raise ValueError("Dataset contains empty comments or invalid labels.")
    if rows.groupby(comments)["label"].nunique().gt(1).any():
        raise ValueError("A normalized comment has conflicting labels.")

    parts = preassigned_partitions(
        rows, labels, lambda part: part["comment"].map(normalize_text_for_dedup)
    )
    return tuple(part.loc[~comments.loc[part.index].duplicated()].copy() for part in parts)


def run(config, pretrained, device):
    if any(path.is_file() for path in config.artifacts_dir.rglob("*")):
        raise ValueError("Use an empty experiment directory for each run.")
    if not (pretrained / "model.safetensors").is_file():
        raise ValueError("Provide a trusted local PhoBERT checkpoint with model.safetensors.")
    corpus_hash = sha256(config.raw_data_file)
    train, validation, test = prepare_partitions(config.raw_data_file, config.labels)
    model_hashes = {
        path.name: sha256(path) for path in sorted(pretrained.iterdir())
        if path.is_file() and path.suffix in {".json", ".txt", ".codes", ".safetensors"}
    }
    set_seed(config.seed)
    baseline_params = {
        "use_segmentation": False, "ngram_range": (1, 2), "sublinear_tf": True,
        "min_df": 1, "max_features": 10000, "C": 1.0, "class_weight": "balanced",
    }
    baseline = build_and_fit_final_pipeline(train, baseline_params, config)
    joblib.dump(baseline, config.model_dir / "tfidf_logistic_baseline.joblib")
    _, _, history, training = train_phobert(config, train, validation, device)
    if sha256(config.raw_data_file) != corpus_hash:
        raise RuntimeError("The corpus changed during the run.")

    base, base_labels, _ = evaluate_baseline_test(baseline, test, config)
    pho, pho_labels, _ = evaluate_phobert_test(
        config.model_dir / "phobert_best", test, config, device
    )
    pho.pop("checkpoint")
    training.pop("best_model_local_path")
    save_json({
        "dataset_sha256": corpus_hash,
        "pretrained_sha256": model_hashes,
        "split_class_counts": {
            name: part["label"].value_counts().to_dict()
            for name, part in zip(PARTITIONS, (train, validation, test), strict=True)
        },
        "provided_group_ids": "group" in train,
        "labels": config.labels,
        "seed": config.seed,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device": str(device),
        "baseline_parameters": baseline_params,
        "phobert_training": training,
        "training_history": history,
        "baseline": base,
        "phobert": pho,
        "mcnemar": compute_mcnemar_test(test["label"].tolist(), base_labels, pho_labels),
    }, config.metrics_dir / "test_metrics.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")
    pretrained = args.pretrained.resolve(strict=True)
    config = replace(
        experiment_config(),
        raw_data_file=args.corpus.resolve(strict=True),
        phobert_checkpoint=str(pretrained),
    )
    run(config, pretrained, torch.device(args.device))


if __name__ == "__main__":
    main()
