"""
Prediction routes for single comment, batch analysis, and CSV processing.
Reuses PhoBERTClassifier from src.inference without duplicating model logic.
"""

import csv
import logging
from threading import Lock
import io
import time
from typing import Dict, List, Optional, Tuple
from starlette.concurrency import run_in_threadpool
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from backend.schemas import (
    BatchItemResult,
    BatchPredictRequest,
    BatchPredictResponse,
    CsvInspectResponse,
    HeuristicSignalsSchema,
    MAX_COMMENT_LENGTH,
    PredictRequest,
    PredictResponse,
)
from src.inference import (
    DEFAULT_MODEL_DIR,
    InferenceResult,
    ModelWeightsNotFoundError,
    PhoBERTClassifier,
)

router = APIRouter(prefix="/api", tags=["Prediction"])
logger = logging.getLogger(__name__)

MAX_CSV_BYTES = 5 * 1024 * 1024  # 5 MB maximum upload size
MAX_CSV_ROWS = 500               # 500 rows maximum batch size

_classifier: Optional[PhoBERTClassifier] = None
_classifier_lock = Lock()


def get_classifier(model_dir: Optional[str] = None) -> PhoBERTClassifier:
    """Lazy-load and cache the PhoBERT classifier singleton."""
    global _classifier
    with _classifier_lock:
        if model_dir is None and _classifier is not None:
            return _classifier

        effective_dir = model_dir or DEFAULT_MODEL_DIR
        try:
            missing = []
            if not PhoBERTClassifier.is_model_available(effective_dir):
                missing = PhoBERTClassifier.get_missing_checkpoint_files(effective_dir)
                raise ModelWeightsNotFoundError("Incomplete checkpoint")
            instance = PhoBERTClassifier(model_dir=effective_dir)
        except (ModelWeightsNotFoundError, OSError) as exc:
            logger.warning("PhoBERT checkpoint unavailable (%s)", type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": "ModelWeightsUnavailable",
                    "message": "Place a complete, readable checkpoint in artifacts/model/phobert_best.",
                    "missing_files": missing if isinstance(exc, ModelWeightsNotFoundError) else [],
                },
            ) from exc
        except Exception as exc:
            logger.error("PhoBERT initialization failed (%s)", type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"error": "ModelInitializationError", "message": "Could not initialize PhoBERT."},
            ) from exc

        if model_dir is None:
            _classifier = instance
        return instance


async def _read_csv_content(file: UploadFile) -> str:
    """Validate file extension and size, then decode using UTF-8 or UTF-8-SIG."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tệp tải lên phải có định dạng CSV (.csv).",
        )

    chunks = []
    total_bytes = 0
    chunk_size = 64 * 1024
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_CSV_BYTES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Dung lượng tệp vượt quá giới hạn 5 MB. Dung lượng đo được: {round(total_bytes / (1024 * 1024), 2)} MB.",
            )
        chunks.append(chunk)

    try:
        return b"".join(chunks).decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tệp CSV phải được mã hóa theo chuẩn UTF-8 hoặc UTF-8-SIG.",
        ) from exc


def _parse_and_normalize_csv(decoded: str) -> Tuple[List[str], List[Dict[str, str]]]:
    """
    Parse CSV content, normalize headers (strip whitespace), validate uniqueness and non-emptiness,
    and return canonical column names and row dictionaries using the exact canonical column keys.
    """
    reader = csv.reader(io.StringIO(decoded, newline=""), strict=True)
    try:
        raw_headers = next(row for row in reader if row and (len(row) > 1 or row[0].strip()))
    except (StopIteration, csv.Error):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tệp CSV rỗng hoặc không có dòng tiêu đề (header).",
        )

    if not raw_headers or all(h.strip() == "" for h in raw_headers):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tệp CSV rỗng hoặc không có dòng tiêu đề (header).",
        )

    canonical_columns: List[str] = []
    seen: set[str] = set()
    for idx, h in enumerate(raw_headers):
        norm = h.strip()
        if not norm:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Tệp CSV chứa cột thứ {idx + 1} có tiêu đề rỗng (blank header).",
            )
        norm_lower = norm.lower()
        if norm_lower in seen:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Tiêu đề cột thứ {idx + 1} bị trùng lặp. Vui lòng đổi tên cột.",
            )
        seen.add(norm_lower)
        canonical_columns.append(norm)

    rows: List[Dict[str, str]] = []
    num_cols = len(canonical_columns)
    try:
        for raw_row in reader:
            if not raw_row or all(not cell.strip() for cell in raw_row):
                continue
            if len(raw_row) != num_cols:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Dòng CSV {reader.line_num} có số cột khác dòng tiêu đề.",
                )
            rows.append(dict(zip(canonical_columns, raw_row)))
    except csv.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Định dạng CSV không hợp lệ tại dòng {reader.line_num}.",
        ) from exc

    return canonical_columns, rows


def _detect_candidate_column(columns: List[str]) -> str:
    """Identify candidate comment columns or fallback to first column."""
    candidates = ["comment", "text", "noi_dung", "binh_luan", "content", "comments", "cau"]
    for c in candidates:
        for col in columns:
            if col.strip().lower() == c:
                return col
    return columns[0]


@router.post("/inspect-csv", response_model=CsvInspectResponse)
async def inspect_csv(file: UploadFile = File(...)) -> CsvInspectResponse:
    """Inspect CSV headers, row count, detect text column, and return preview."""
    decoded = await _read_csv_content(file)
    columns, rows = _parse_and_normalize_csv(decoded)

    detected_col = _detect_candidate_column(columns)
    row_count = len(rows)
    preview = rows[:5]

    is_valid = 0 < row_count <= MAX_CSV_ROWS
    error_message = None
    if row_count == 0:
        error_message = "Tệp CSV không chứa dòng dữ liệu nào."
    elif row_count > MAX_CSV_ROWS:
        error_message = (
            f"Tệp chứa {row_count} dòng, vượt quá giới hạn tối đa {MAX_CSV_ROWS} dòng. "
            "Vui lòng cắt giảm tệp trước khi xử lý."
        )

    return CsvInspectResponse(
        filename=file.filename or "uploaded.csv",
        columns=columns,
        detected_text_column=detected_col,
        row_count=row_count,
        max_rows_allowed=MAX_CSV_ROWS,
        is_valid=is_valid,
        preview_rows=preview,
        error_message=error_message,
    )


@router.post("/predict", response_model=PredictResponse)
def predict_single(req: PredictRequest) -> PredictResponse:
    """Run PhoBERT inference on a single Vietnamese social media comment."""
    classifier = get_classifier()
    try:
        res: InferenceResult = classifier.predict(req.text)
        return PredictResponse(
            predicted_label=res.predicted_label,
            confidence=res.confidence,
            probabilities=res.probabilities,
            segmented_text=res.segmented_comment,
            heuristic_signals=HeuristicSignalsSchema(**res.heuristic_signals),
            latency_ms=res.latency_ms,
        )
    except Exception as exc:
        logger.error("PhoBERT prediction failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Không thể phân loại bình luận.",
        ) from exc


@router.post("/predict-batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    """Run batch PhoBERT inference on a list of Vietnamese comments (max 500)."""
    classifier = get_classifier()
    start_time = time.perf_counter()

    try:
        raw_results: List[InferenceResult] = classifier.predict_batch(req.comments)
        if len(raw_results) != len(req.comments):
            raise RuntimeError("Incomplete classification batch")
    except Exception as exc:
        logger.error("PhoBERT batch prediction failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Không thể phân loại lô bình luận.",
        ) from exc

    total_time_ms = round((time.perf_counter() - start_time) * 1000, 2)

    class_dist: Dict[str, int] = {"positive": 0, "negative": 0, "neutral": 0, "toxic": 0}
    batch_items: List[BatchItemResult] = []
    total_conf = 0.0

    for idx, r in enumerate(raw_results):
        class_dist[r.predicted_label] = class_dist.get(r.predicted_label, 0) + 1
        total_conf += r.confidence
        batch_items.append(
            BatchItemResult(
                id=idx + 1,
                text=r.comment,
                segmented_text=r.segmented_comment,
                predicted_label=r.predicted_label,
                confidence=r.confidence,
                probabilities=r.probabilities,
                heuristic_signals=HeuristicSignalsSchema(**r.heuristic_signals),
            )
        )

    mean_conf = round(total_conf / len(raw_results), 4) if raw_results else 0.0

    return BatchPredictResponse(
        results=batch_items,
        total_count=len(batch_items),
        class_distribution=class_dist,
        mean_confidence=mean_conf,
        total_latency_ms=total_time_ms,
    )


@router.post("/predict-csv", response_model=BatchPredictResponse)
async def predict_csv(
    file: UploadFile = File(...),
    text_column: Optional[str] = Form(None),
) -> BatchPredictResponse:
    """
    Parse an uploaded CSV file, extract Vietnamese comments, and run batch classification.
    Safe practical limit: maximum 500 rows. Zero silent truncation.
    """
    decoded = await _read_csv_content(file)
    columns, rows = _parse_and_normalize_csv(decoded)

    if text_column and text_column.strip():
        col = text_column.strip()
        if col not in columns:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cột đã chọn không tồn tại trong tệp CSV.",
            )
        target_col = col
    else:
        target_col = _detect_candidate_column(columns)

    total_rows = len(rows)
    if total_rows > MAX_CSV_ROWS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Tệp CSV chứa {total_rows} dòng dữ liệu, vượt quá giới hạn tối đa {MAX_CSV_ROWS} dòng. "
                "Vui lòng cắt giảm tệp xuống 500 dòng hoặc ít hơn trước khi xử lý."
            ),
        )
    if total_rows == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tệp CSV không chứa dòng dữ liệu nào.",
        )

    comments: List[str] = []
    for r in rows:
        val = r.get(target_col, "")
        if val is not None and str(val).strip():
            comments.append(str(val).strip())

    if not comments:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Không tìm thấy bình luận hợp lệ (không rỗng) trong cột đã chọn.",
        )

    if any(len(comment) > MAX_COMMENT_LENGTH for comment in comments):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Mỗi bình luận chỉ được có tối đa {MAX_COMMENT_LENGTH} ký tự.",
        )

    request = BatchPredictRequest(comments=comments)
    return await run_in_threadpool(predict_batch, request)
