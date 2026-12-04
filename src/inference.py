"""
Reusable inference module for Vietnamese Social Media Comment Classification.

Phase vn-social-008:
- Centralizes loading of the frozen PhoBERT champion checkpoint (`artifacts/model/phobert_best`).
- Enforces the frozen canonical inference preprocessing contract:
    1. Deterministic PyVi syllable/word segmentation (`segment_vietnamese`).
    2. PhoBERT subword tokenization (`max_length=64`).
    3. Frozen 4-class label taxonomy (`id2label = {0: "positive", 1: "negative", 2: "neutral", 3: "toxic"}`).
- Enforces sample-level prediction invariants:
    1. argmax(probabilities) == predicted_label
    2. sum(probabilities) == 1.0 +- 1e-4
    3. labels decode strictly into ['positive', 'negative', 'neutral', 'toxic']
- Detects descriptive heuristic linguistic signals (slang, non-diacritic, emojis, profanity, short comments).
- Fails gracefully with actionable guidance when weights are absent (never downloads implicitly, never fabricates output).
"""

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import Config, default_config
from src.preprocess import detect_linguistic_phenomena, segment_vietnamese
from src.utils import setup_logger

logger = setup_logger("inference")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = Path(
    os.environ.get("PHOBERT_MODEL_DIR", REPO_ROOT / "artifacts" / "model" / "phobert_best")
).expanduser().resolve()


class ModelWeightsNotFoundError(FileNotFoundError):
    """Raised when local PhoBERT weights are absent from artifacts directory."""
    pass


@dataclass
class InferenceResult:
    """Structured inference payload for a classified Vietnamese comment."""
    comment: str
    segmented_comment: str
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    heuristic_signals: Dict[str, Any]
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


REQUIRED_CHECKPOINT_FILES: Tuple[str, ...] = (
    "model.safetensors",
    "config.json",
    "vocab.txt",
    "bpe.codes",
    "tokenizer_config.json",
)


class PhoBERTClassifier:
    """
    Reusable inference wrapper for the fine-tuned PhoBERT sequence classifier.
    Decoupled from UI layers for reusability across scripts, tests, and APIs.
    """

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        config: Optional[Config] = None,
        device: Optional[str] = None,
    ) -> None:
        self.config = config or default_config
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR

        # Validate complete checkpoint availability locally
        missing_files = self.get_missing_checkpoint_files(self.model_dir)
        if missing_files:
            raise ModelWeightsNotFoundError(
                f"PhoBERT checkpoint directory at '{self.model_dir}' is missing required file(s): "
                f"{missing_files}.\n"
                f"Per project protocol, large model weights (~540MB safetensors) and tokenizer files "
                f"must be retained locally and are excluded from Git tracking via .gitignore. To run inference, "
                f"please retain or place the complete trained 'phobert_best' checkpoint directory into '{self.model_dir}'."
            )

        # Device selection
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if self.device.type == "cpu":
            torch.set_num_threads(8)

        logger.info(f"Loading PhoBERT tokenizer from local checkpoint: {self.model_dir}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir), use_fast=False, local_files_only=True
        )

        logger.info(f"Loading PhoBERT model weights from local checkpoint: {self.model_dir} onto {self.device}")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_dir), local_files_only=True
        )
        self.model.to(self.device)
        self.model.eval()

        # Invariant check: verify model config matches project label mapping
        for idx, label in self.config.id2label.items():
            model_label = self.model.config.id2label.get(idx) or self.model.config.id2label.get(str(idx))
            if model_label != label:
                raise ValueError(
                    f"Model id2label mismatch at index {idx}: expected '{label}', got '{model_label}'"
                )

    @staticmethod
    def get_missing_checkpoint_files(model_dir: Optional[Path] = None) -> List[str]:
        """Return list of required checkpoint/tokenizer files missing from directory."""
        target_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        if not target_dir.exists() or not target_dir.is_dir():
            return list(REQUIRED_CHECKPOINT_FILES)
        return [f for f in REQUIRED_CHECKPOINT_FILES if not (target_dir / f).is_file()]

    @staticmethod
    def is_model_available(model_dir: Optional[Path] = None) -> bool:
        """Check if local checkpoint directory exists with all required model and tokenizer files."""
        target_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        if not target_dir.exists() or not target_dir.is_dir():
            return False
        return len(PhoBERTClassifier.get_missing_checkpoint_files(target_dir)) == 0

    def predict(self, comment: str) -> InferenceResult:
        """
        Execute deterministic inference on a single Vietnamese social-media comment:
        1. Extract heuristic linguistic phenomena signals.
        2. Apply PyVi word segmentation.
        3. Tokenize with PhoBERT tokenizer (max_length=64).
        4. Model forward pass and softmax probabilities.
        5. Verify sample-level invariants (argmax == pred, sum == 1.0, 4 classes).
        """
        if not isinstance(comment, str) or not comment.strip():
            raise ValueError("Input comment must be a non-empty string.")

        start_time = time.perf_counter()
        raw_comment = comment.strip()

        # 1. Descriptive heuristic signal extraction (NOT predictive features)
        heuristic_signals = detect_linguistic_phenomena(raw_comment)

        # 2. Canonical PyVi word segmentation
        segmented = segment_vietnamese(raw_comment)

        # 3. Tokenization with max_length=64
        encodings = self.tokenizer(
            segmented,
            truncation=True,
            padding=False,
            max_length=self.config.max_length,
            return_tensors="pt",
        )

        input_ids = encodings["input_ids"].to(self.device)
        attention_mask = encodings["attention_mask"].to(self.device)

        # 4. Model forward pass
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits.squeeze(0).cpu()
            probs = torch.softmax(logits, dim=-1).numpy()

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        # 5. Invariant assertions
        prob_sum = float(np.sum(probs))
        if abs(prob_sum - 1.0) >= 1e-4:
            raise ValueError(f"Inference error: probabilities do not sum to 1.0: {prob_sum}")

        pred_idx = int(np.argmax(probs))
        pred_label = self.config.id2label[pred_idx]

        if pred_label not in self.config.labels:
            raise ValueError(f"Inference error: predicted label '{pred_label}' not in project taxonomy.")

        probabilities = {
            self.config.id2label[i]: round(float(probs[i]), 4)
            for i in range(self.config.num_classes)
        }

        confidence = probabilities[pred_label]

        return InferenceResult(
            comment=raw_comment,
            segmented_comment=segmented,
            predicted_label=pred_label,
            confidence=confidence,
            probabilities=probabilities,
            heuristic_signals=heuristic_signals,
            latency_ms=latency_ms,
        )

    def predict_batch(self, comments: List[str]) -> List[InferenceResult]:
        """Classify a list of comments sequentially with full invariant checks."""
        return [self.predict(c) for c in comments if isinstance(c, str) and c.strip()]
