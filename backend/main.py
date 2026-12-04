"""
FastAPI application entry point.
Mounts routers, configures CORS, and provides global error handling.
"""

from pathlib import Path
import sys
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Ensure repository root is on sys.path so src.* is readily importable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.request_guard import PredictionRequestGuard
from backend.routers import health, predict

app = FastAPI(
    title="Vietnamese Social Media Intelligence API (PhoBERT)",
    description=(
        "REST API serving fine-tuned PhoBERT comment classification, "
        "reusable PyVi word segmentation, heuristic diagnostics, and frozen benchmark metrics."
    ),
    version="1.0.0",
)

# Allow JSON escaping and multipart envelope overhead in addition to field limits.
csv_request_limit = predict.MAX_CSV_BYTES + 64 * 1024
app.add_middleware(
    PredictionRequestGuard,
    limits={
        "/api/predict": 32 * 1024,
        "/api/predict-batch": 12 * 1024 * 1024,
        "/api/inspect-csv": csv_request_limit,
        "/api/predict-csv": csv_request_limit,
    },
    error_detail="Yêu cầu vượt quá giới hạn dung lượng.",
)

# Configure CORS for local React development with explicit local origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Mount API routers
app.include_router(health.router)
app.include_router(predict.router)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request, error: RequestValidationError) -> JSONResponse:
    detail = [
        {"loc": issue["loc"], "type": issue["type"], "msg": "Trường yêu cầu không hợp lệ."}
        for issue in error.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/")
def root_endpoint() -> JSONResponse:
    """Root metadata and API documentation pointer."""
    return JSONResponse(
        content={
            "app": "Vietnamese Social Media Intelligence API",
            "model": "vinai/phobert-base-v2",
            "taxonomy": ["positive", "negative", "neutral", "toxic"],
            "docs_url": "/docs",
            "health_url": "/api/health",
            "benchmark_url": "/api/benchmark",
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
