"""
Configuration module for Vietnamese Social Media Comment Classification.
Centralizes paths, hyperparameters, and environment settings.
"""

from dataclasses import dataclass, field, replace
import os
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class Config:
    # Random seed for reproducible experiments
    seed: int = 42

    # Paths (relative to repository root for portability)
    repo_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    data_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "data")
    raw_data_file: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "data" / "vne_dataset.csv"
    )
    artifacts_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "artifacts"
    )
    figures_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "artifacts" / "figures"
    )
    metrics_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "artifacts" / "metrics"
    )
    model_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "artifacts" / "model"
    )

    # Dataset splits
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # Label definitions (4-class classification)
    labels: List[str] = field(
        default_factory=lambda: ["positive", "negative", "neutral", "toxic"]
    )
    num_classes: int = 4
    label2id: Dict[str, int] = field(
        default_factory=lambda: {
            "positive": 0,
            "negative": 1,
            "neutral": 2,
            "toxic": 3,
        }
    )
    id2label: Dict[int, str] = field(
        default_factory=lambda: {
            0: "positive",
            1: "negative",
            2: "neutral",
            3: "toxic",
        }
    )

    # Selected baseline hyperparameters (optimized on Validation Macro F1)
    baseline_use_segmentation: bool = False
    baseline_ngram_range: tuple = (1, 2)
    baseline_sublinear_tf: bool = True
    baseline_min_df: int = 1
    baseline_max_features: Optional[int] = None
    baseline_c: float = 5.0
    baseline_class_weight: Optional[str] = None

    # PhoBERT hyperparameters (for Transformer fine-tuning phase)
    phobert_checkpoint: str = "vinai/phobert-base-v2"
    max_length: int = 64
    batch_size: int = 32
    learning_rate: float = 2e-5
    num_epochs: int = 4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01

    def __post_init__(self):
        # Ensure artifact subdirectories exist
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)


# Default global configuration instance
default_config = Config()


def experiment_config() -> Config:
    """Keep voluntary reproductions separate from the frozen portfolio artifacts."""
    value = os.environ.get("PHOBERT_RUN_DIR")
    if not value:
        raise RuntimeError("Set PHOBERT_RUN_DIR to a separate experiment directory.")
    run_dir = Path(value).expanduser().resolve()
    root = default_config.repo_root
    if run_dir.is_relative_to(root) and not run_dir.is_relative_to(root / "artifacts" / "runs"):
        raise RuntimeError("Inside the repository, PHOBERT_RUN_DIR must be under artifacts/runs/.")
    source = os.environ.get("PHOBERT_DATA_PATH")
    return replace(
        default_config,
        raw_data_file=Path(source).expanduser().resolve() if source else default_config.raw_data_file,
        artifacts_dir=run_dir,
        metrics_dir=run_dir / "metrics",
        figures_dir=run_dir / "figures",
        model_dir=run_dir / "model",
    )
