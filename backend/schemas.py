"""
Pydantic v2 schemas for the FastAPI backend.
Strictly types all incoming requests and outgoing API responses.
"""

from typing import Annotated, Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

TargetLabelType = Literal["positive", "negative", "neutral", "toxic"]


class HealthResponse(BaseModel):
    status: str = Field(..., description="'healthy' if model is ready, 'degraded' if checkpoint missing")
    model_available: bool = Field(..., description="Whether local checkpoint directory contains all required assets")
    device: str = Field(..., description="Compute device ('cpu' or 'cuda')")
    missing_files: List[str] = Field(default_factory=list, description="List of missing required checkpoint files")
    version: str = Field(default="1.0.0", description="Backend API version")


class ModelInfoResponse(BaseModel):
    base_model: str = Field(default="vinai/phobert-base-v2")
    architecture: str = Field(default="RoBERTa sequence classification (135M params, 12 layers, 768 hidden)")
    taxonomy: List[str] = Field(default_factory=lambda: ["positive", "negative", "neutral", "toxic"])
    max_sequence_length: int = Field(default=64)
    truncation_rate: str = Field(default="0.00% (max observed subwords = 25)")
    segmenter: str = Field(default="Deterministic PyVi compound segmentation")
    is_available: bool = Field(...)
    missing_files: List[str] = Field(default_factory=list)
    checkpoint_dir: str = Field(default="artifacts/model/phobert_best")


class PerClassMetrics(BaseModel):
    precision: float
    recall: float
    f1_score: float
    support: int


class BenchmarkResponse(BaseModel):
    test_frozen: bool = Field(default=True)
    canonical_split_fingerprint: str
    test_rows: int = Field(default=739)
    baseline_model_name: str
    baseline_macro_f1: float
    baseline_accuracy: float
    baseline_weighted_f1: float
    phobert_model_name: str
    phobert_macro_f1: float
    phobert_accuracy: float
    phobert_weighted_f1: float
    delta_macro_f1: float
    delta_accuracy: float
    mcnemar_chi2: float
    mcnemar_p_value: float
    baseline_per_class: Dict[str, PerClassMetrics]
    phobert_per_class: Dict[str, PerClassMetrics]


class HeuristicSignalsSchema(BaseModel):
    has_emoji: bool
    has_no_diacritics: bool
    has_slang: bool
    has_profanity: bool
    is_short: bool
    word_len: int
    char_len: Optional[int] = None
    emoji_count: Optional[int] = None
    has_url: Optional[bool] = None
    is_all_caps: Optional[bool] = None
    has_diacritics: Optional[bool] = None
    slang_count: Optional[int] = None
    profanity_count: Optional[int] = None
    matched_slang: Optional[List[str]] = None
    matched_profanity: Optional[List[str]] = None


MAX_COMMENT_LENGTH = 2000


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_COMMENT_LENGTH, description="Vietnamese raw comment to classify")

    @field_validator("text")
    @classmethod
    def validate_non_empty(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Comment text must not be empty or whitespace only.")
        return stripped


class PredictResponse(BaseModel):
    predicted_label: TargetLabelType = Field(..., description="One of: positive, negative, neutral, toxic")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Argmax probability")
    probabilities: Dict[str, float] = Field(..., description="Normalized probability distribution over all 4 classes")
    segmented_text: str = Field(..., description="PyVi compound-segmented text")
    heuristic_signals: HeuristicSignalsSchema = Field(..., description="Diagnostic signals (slang, emojis, profanity, etc.)")
    latency_ms: float = Field(..., ge=0.0, description="Inference latency in milliseconds")


class BatchPredictRequest(BaseModel):
    comments: List[Annotated[str, Field(max_length=MAX_COMMENT_LENGTH)]] = Field(..., min_length=1, max_length=500, description="List of Vietnamese comments (max 500)")

    @field_validator("comments")
    @classmethod
    def validate_comments_list(cls, v: List[str]) -> List[str]:
        cleaned = [c.strip() for c in v if c and c.strip()]
        if not cleaned:
            raise ValueError("Batch must contain at least one non-empty comment.")
        return cleaned


class BatchItemResult(BaseModel):
    id: int
    text: str
    segmented_text: str
    predicted_label: TargetLabelType
    confidence: float
    probabilities: Dict[str, float]
    heuristic_signals: HeuristicSignalsSchema


class BatchPredictResponse(BaseModel):
    results: List[BatchItemResult]
    total_count: int
    class_distribution: Dict[str, int]
    mean_confidence: float
    total_latency_ms: float


class CsvInspectResponse(BaseModel):
    filename: Optional[str] = None
    columns: List[str]
    detected_text_column: str
    row_count: int
    max_rows_allowed: int = 500
    is_valid: bool
    preview_rows: List[Dict[str, str]] = Field(default_factory=list)
    error_message: Optional[str] = None


class StructuredErrorDetail(BaseModel):
    error: str = Field(..., description="Machine-readable error type identifier, e.g. ModelWeightsUnavailable")
    message: str = Field(..., description="Human-readable troubleshooting explanation")
    missing_files: List[str] = Field(default_factory=list, description="List of missing required assets if applicable")


class StructuredErrorResponse(BaseModel):
    detail: StructuredErrorDetail
