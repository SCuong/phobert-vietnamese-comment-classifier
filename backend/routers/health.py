"""
Health, Model Information, and Frozen Benchmark routers.
Provides system diagnostics and reads authoritative frozen metrics directly from disk.
"""

import json
from pathlib import Path
from typing import Any, Dict
import torch
from fastapi import APIRouter, HTTPException

from backend.schemas import BenchmarkResponse, HealthResponse, ModelInfoResponse, PerClassMetrics
from src.config import default_config
from src.inference import DEFAULT_MODEL_DIR, PhoBERTClassifier

router = APIRouter(prefix="/api", tags=["System & Benchmark"])

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BENCHMARK_PATH = REPO_ROOT / "artifacts" / "metrics" / "final_test_metrics.json"


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Return backend operational status, model availability, and compute device."""
    model_available = PhoBERTClassifier.is_model_available(DEFAULT_MODEL_DIR)
    missing_files = PhoBERTClassifier.get_missing_checkpoint_files(DEFAULT_MODEL_DIR)
    device_name = "cuda" if torch.cuda.is_available() else "cpu"

    status = "healthy" if model_available else "degraded"
    return HealthResponse(
        status=status,
        model_available=model_available,
        device=device_name,
        missing_files=missing_files,
        version="1.0.0",
    )


@router.get("/model-info", response_model=ModelInfoResponse)
def get_model_info() -> ModelInfoResponse:
    """Return static and dynamic metadata regarding the PhoBERT classifier."""
    model_available = PhoBERTClassifier.is_model_available(DEFAULT_MODEL_DIR)
    missing_files = PhoBERTClassifier.get_missing_checkpoint_files(DEFAULT_MODEL_DIR)

    return ModelInfoResponse(
        base_model="vinai/phobert-base-v2",
        architecture="RoBERTa sequence classification (135M params, 12 layers, 768 hidden, 12 heads)",
        taxonomy=default_config.labels,
        max_sequence_length=default_config.max_length,
        truncation_rate="0.00% (max observed subwords = 25)",
        segmenter="Deterministic PyVi compound segmentation (segment_vietnamese)",
        is_available=model_available,
        missing_files=missing_files,
        checkpoint_dir=str(DEFAULT_MODEL_DIR),
    )


def _require_key(container: Dict[str, Any], key: str, section_name: str) -> Any:
    """Strictly retrieve a key from a dictionary or raise ValueError with exact location."""
    if key not in container:
        raise ValueError(f"Missing required key '{key}' in section '{section_name}' of benchmark artifact.")
    return container[key]


@router.get("/benchmark", response_model=BenchmarkResponse)
def get_benchmark() -> BenchmarkResponse:
    """Load authoritative frozen benchmark results directly from artifacts/metrics/final_test_metrics.json."""
    if not BENCHMARK_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Authoritative benchmark artifact not found at '{BENCHMARK_PATH}'.",
        )

    try:
        with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        test_frozen = _require_key(data, "test_frozen", "root")
        prov = _require_key(data, "split_provenance", "root")
        fingerprint = _require_key(prov, "canonical_split_fingerprint", "split_provenance")
        test_rows = _require_key(prov, "test_rows", "split_provenance")

        baseline = _require_key(data, "baseline_test_metrics", "root")
        baseline_name = _require_key(baseline, "model_name", "baseline_test_metrics")
        baseline_macro_f1 = _require_key(baseline, "macro_f1", "baseline_test_metrics")
        baseline_accuracy = _require_key(baseline, "accuracy", "baseline_test_metrics")
        baseline_weighted_f1 = _require_key(baseline, "weighted_f1", "baseline_test_metrics")
        baseline_per_class_raw = _require_key(baseline, "per_class_metrics", "baseline_test_metrics")

        phobert = _require_key(data, "phobert_test_metrics", "root")
        phobert_name = _require_key(phobert, "model_name", "phobert_test_metrics")
        phobert_macro_f1 = _require_key(phobert, "macro_f1", "phobert_test_metrics")
        phobert_accuracy = _require_key(phobert, "accuracy", "phobert_test_metrics")
        phobert_weighted_f1 = _require_key(phobert, "weighted_f1", "phobert_test_metrics")
        phobert_per_class_raw = _require_key(phobert, "per_class_metrics", "phobert_test_metrics")

        comparison = _require_key(data, "comparison_on_test", "root")
        delta_macro_f1 = _require_key(comparison, "delta_macro_f1", "comparison_on_test")
        delta_accuracy = _require_key(comparison, "delta_accuracy", "comparison_on_test")

        stat_test = _require_key(data, "statistical_test", "root")
        mcnemar_chi2 = _require_key(stat_test, "mcnemar_chi2_statistic", "statistical_test")
        mcnemar_p_value = _require_key(stat_test, "p_value", "statistical_test")

        baseline_per_class = {
            k: PerClassMetrics(
                precision=_require_key(v, "precision", f"baseline.per_class.{k}"),
                recall=_require_key(v, "recall", f"baseline.per_class.{k}"),
                f1_score=_require_key(v, "f1_score", f"baseline.per_class.{k}"),
                support=_require_key(v, "support", f"baseline.per_class.{k}"),
            )
            for k, v in baseline_per_class_raw.items()
        }

        phobert_per_class = {
            k: PerClassMetrics(
                precision=_require_key(v, "precision", f"phobert.per_class.{k}"),
                recall=_require_key(v, "recall", f"phobert.per_class.{k}"),
                f1_score=_require_key(v, "f1_score", f"phobert.per_class.{k}"),
                support=_require_key(v, "support", f"phobert.per_class.{k}"),
            )
            for k, v in phobert_per_class_raw.items()
        }

        return BenchmarkResponse(
            test_frozen=bool(test_frozen),
            canonical_split_fingerprint=str(fingerprint),
            test_rows=int(test_rows),
            baseline_model_name=str(baseline_name),
            baseline_macro_f1=float(baseline_macro_f1),
            baseline_accuracy=float(baseline_accuracy),
            baseline_weighted_f1=float(baseline_weighted_f1),
            phobert_model_name=str(phobert_name),
            phobert_macro_f1=float(phobert_macro_f1),
            phobert_accuracy=float(phobert_accuracy),
            phobert_weighted_f1=float(phobert_weighted_f1),
            delta_macro_f1=float(delta_macro_f1),
            delta_accuracy=float(delta_accuracy),
            mcnemar_chi2=float(mcnemar_chi2),
            mcnemar_p_value=float(mcnemar_p_value),
            baseline_per_class=baseline_per_class,
            phobert_per_class=phobert_per_class,
        )
    except (ValueError, KeyError) as e:
        raise HTTPException(
            status_code=500,
            detail=f"Authoritative benchmark artifact is malformed or missing key: {str(e)}",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to parse benchmark metrics: {str(e)}")
