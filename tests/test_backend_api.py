"""
Unit and API integration tests for the FastAPI backend.
Asserts schema contracts, frozen benchmark reflection, input validation, CSV upload limits, and inference invariants.
"""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.main import app
from backend.routers import health, predict
from src.inference import (
    DEFAULT_MODEL_DIR,
    InferenceResult,
    ModelWeightsNotFoundError,
    PhoBERTClassifier,
)


class TestBackendAPI(unittest.TestCase):
    """Test suite asserting FastAPI endpoints, health checks, and prediction contracts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        cls.has_model = PhoBERTClassifier.is_model_available(DEFAULT_MODEL_DIR)

    def test_root_endpoint(self) -> None:
        """Verify root endpoint returns API metadata."""
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("app", data)
        self.assertIn("taxonomy", data)
        self.assertEqual(len(data["taxonomy"]), 4)

    def test_health_endpoint(self) -> None:
        """Verify /api/health returns operational status and model readiness."""
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("status", data)
        self.assertIn("model_available", data)
        self.assertIn("device", data)
        self.assertIn("version", data)
        self.assertEqual(data["model_available"], self.has_model)

    def test_model_info_endpoint(self) -> None:
        """Verify /api/model-info reflects canonical project configuration."""
        resp = self.client.get("/api/model-info")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["base_model"], "vinai/phobert-base-v2")
        self.assertEqual(data["max_sequence_length"], 64)
        self.assertEqual(data["taxonomy"], ["positive", "negative", "neutral", "toxic"])
        self.assertEqual(data["is_available"], self.has_model)

    def test_benchmark_endpoint_matches_frozen_metrics(self) -> None:
        """Verify /api/benchmark loads and reflects exact authoritative frozen Test metrics."""
        resp = self.client.get("/api/benchmark")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["test_frozen"])
        self.assertEqual(data["test_rows"], 739)
        self.assertEqual(
            data["canonical_split_fingerprint"],
            "0dbca436b68ca937f3eee0535d766599501bb85e72b95bf0058d5fd1a75e9a10",
        )
        self.assertEqual(data["baseline_macro_f1"], 0.7806)
        self.assertEqual(data["baseline_accuracy"], 0.7808)
        self.assertEqual(data["phobert_macro_f1"], 0.8228)
        self.assertEqual(data["phobert_accuracy"], 0.8281)
        self.assertAlmostEqual(data["delta_macro_f1"], 0.0422, places=4)
        self.assertAlmostEqual(data["delta_accuracy"], 0.0473, places=4)
        self.assertAlmostEqual(data["mcnemar_chi2"], 8.3165, places=4)
        self.assertAlmostEqual(data["mcnemar_p_value"], 0.00393, places=5)
        self.assertEqual(len(data["phobert_per_class"]), 4)

    def test_benchmark_malformed_fails_loudly_without_fallback(self) -> None:
        """Verify that missing or malformed keys in benchmark JSON raise 500 without silent numeric fallbacks."""
        original_path = health.BENCHMARK_PATH
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            # Corrupted benchmark payload missing statistical_test
            json.dump({"test_frozen": True, "split_provenance": {}}, tmp)
            tmp_path = Path(tmp.name)

        try:
            health.BENCHMARK_PATH = tmp_path
            resp = self.client.get("/api/benchmark")
            self.assertEqual(resp.status_code, 500)
            self.assertIn("malformed or missing key", resp.json()["detail"])
        finally:
            health.BENCHMARK_PATH = original_path
            if tmp_path.exists():
                tmp_path.unlink()

    def test_single_predict_input_validation(self) -> None:
        """Verify /api/predict rejects empty or whitespace-only inputs with 422."""
        resp = self.client.post("/api/predict", json={"text": ""})
        self.assertEqual(resp.status_code, 422)

        resp2 = self.client.post("/api/predict", json={"text": "   \n\t  "})
        self.assertEqual(resp2.status_code, 422)

    def test_single_predict_canonical_heuristic_schema(self) -> None:
        """Verify heuristic keys match canonical Python definitions: has_emoji, has_no_diacritics, etc."""
        if not self.has_model:
            self.skipTest("Local model checkpoint not found.")

        # Text with emoji and no diacritics
        resp = self.client.post("/api/predict", json={"text": "san pham rat dep 😍"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        h = data["heuristic_signals"]

        # Exact canonical keys required
        self.assertIn("has_emoji", h)
        self.assertIn("has_no_diacritics", h)
        self.assertIn("has_slang", h)
        self.assertIn("has_profanity", h)
        self.assertIn("is_short", h)
        self.assertIn("word_len", h)

        self.assertTrue(h["has_emoji"])
        self.assertTrue(h["has_no_diacritics"])

    def test_single_predict_success_or_graceful_missing(self) -> None:
        """Verify probability invariants when model exists or structured 503 when missing."""
        resp = self.client.post(
            "/api/predict",
            json={"text": "Sản phẩm chất lượng rất tốt, giao hàng nhanh chóng!"},
        )

        if self.has_model:
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertIn(data["predicted_label"], ["positive", "negative", "neutral", "toxic"])
            self.assertGreater(data["confidence"], 0.0)
            self.assertEqual(len(data["probabilities"]), 4)
            # Invariant: probabilities sum to 1.0 +- 1e-3
            prob_sum = sum(data["probabilities"].values())
            self.assertAlmostEqual(prob_sum, 1.0, places=3)
            # Invariant: argmax matches predicted label
            max_label = max(data["probabilities"], key=data["probabilities"].get)
            self.assertEqual(max_label, data["predicted_label"])
            # PyVi segmented text present
            self.assertTrue(len(data["segmented_text"]) > 0)
            self.assertGreater(data["latency_ms"], 0.0)
        else:
            self.assertEqual(resp.status_code, 503)
            data = resp.json()
            self.assertIn("ModelWeights", str(data))

    def test_batch_predict_flow(self) -> None:
        """Verify batch prediction endpoint on a list of comments."""
        sample_comments = [
            "Khóa học rất hay và bổ ích ạ",
            "Đồ ăn dở tệ, phục vụ kém",
            "Mấy giờ thì bắt đầu vậy shop?",
        ]

        resp = self.client.post("/api/predict-batch", json={"comments": sample_comments})

        if self.has_model:
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["total_count"], 3)
            self.assertEqual(len(data["results"]), 3)
            self.assertEqual(len(data["class_distribution"]), 4)
            self.assertGreater(data["mean_confidence"], 0.0)
            self.assertGreater(data["total_latency_ms"], 0.0)
            for item in data["results"]:
                self.assertIn(item["predicted_label"], ["positive", "negative", "neutral", "toxic"])
        else:
            self.assertEqual(resp.status_code, 503)

    def test_inspect_csv_endpoint(self) -> None:
        """Verify /api/inspect-csv detects headers, row count, candidate column, and preview."""
        csv_content = (
            "id,binh_luan,author\n"
            "1,Thầy dạy rất có tâm và nhiệt tình,user1\n"
            "2,Sản phẩm tốt,user2\n"
        )
        csv_bytes = csv_content.encode("utf-8")
        files = {"file": ("demo.csv", io.BytesIO(csv_bytes), "text/csv")}

        resp = self.client.post("/api/inspect-csv", files=files)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["columns"], ["id", "binh_luan", "author"])
        self.assertEqual(data["detected_text_column"], "binh_luan")
        self.assertEqual(data["row_count"], 2)
        self.assertTrue(data["is_valid"])
        self.assertEqual(len(data["preview_rows"]), 2)

    def test_csv_upload_rejects_non_csv(self) -> None:
        """Verify CSV endpoints reject non-CSV files with HTTP 400."""
        files = {"file": ("data.txt", io.BytesIO(b"Hello world"), "text/plain")}
        resp = self.client.post("/api/inspect-csv", files=files)
        self.assertEqual(resp.status_code, 400)
        self.assertIn(".csv", resp.json()["detail"])

    def test_csv_upload_rejects_empty_or_headerless(self) -> None:
        """Verify empty CSV upload is rejected with 400."""
        files = {"file": ("empty.csv", io.BytesIO(b""), "text/csv")}
        resp = self.client.post("/api/inspect-csv", files=files)
        self.assertEqual(resp.status_code, 400)

    def test_csv_upload_rejects_over_500_rows(self) -> None:
        """Verify CSV containing > 500 rows is rejected with HTTP 400 (zero silent truncation)."""
        lines = ["comment"] + [f"Bình luận kiểm tra dòng thứ {i}" for i in range(505)]
        csv_content = "\n".join(lines)
        files = {"file": ("large.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}

        resp = self.client.post("/api/predict-csv", files=files)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("505", resp.json()["detail"])
        self.assertIn("500", resp.json()["detail"])

    def test_csv_upload_validates_text_column(self) -> None:
        """Verify specified non-existent column is rejected with HTTP 400."""
        csv_content = "id,content\n1,Khóa học rất hay\n"
        files = {"file": ("valid.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
        data = {"text_column": "non_existent_col"}

        resp = self.client.post("/api/predict-csv", files=files, data=data)
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("non_existent_col", resp.text)
        self.assertIn("không tồn tại", resp.json()["detail"])

    def test_csv_upload_utf8_sig_bom_support(self) -> None:
        """Verify UTF-8-SIG (with BOM) CSV files decode smoothly."""
        csv_content = "\ufeffid,comment\n1,Bình luận có BOM UTF-8\n"
        files = {"file": ("bom.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}

        resp = self.client.post("/api/inspect-csv", files=files)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["detected_text_column"], "comment")

    def test_csv_upload_rejects_oversized_5mb(self) -> None:
        """Verify CSV uploads exceeding 5 MB are rejected with HTTP 400."""
        # Preserve the file-level limit even when multipart overhead is allowed.
        oversized_data = b"id,comment\n" + b"a" * (5 * 1024 * 1024)
        self.assertGreater(len(oversized_data), 5 * 1024 * 1024)
        files = {"file": ("oversized.csv", io.BytesIO(oversized_data), "text/csv")}
        resp = self.client.post("/api/inspect-csv", files=files)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("5 MB", resp.json()["detail"])

    def test_csv_skips_leading_and_interspersed_blank_rows(self):
        content = b"\n \ncomment,id\n,\n  ,   \nsynthetic text,1\n\n,2\n"
        files = {"file": ("blank-lines.csv", content, "text/csv")}
        inspection = self.client.post("/api/inspect-csv", files=files)
        self.assertEqual(inspection.status_code, 200)
        self.assertEqual(inspection.json()["row_count"], 2)
        self.assertEqual(inspection.headers["cache-control"], "no-store")
        with patch("backend.routers.predict.predict_batch", return_value={
            "results": [], "total_count": 1, "class_distribution": {},
            "mean_confidence": 0.0, "total_latency_ms": 0.0,
        }) as classify:
            result = self.client.post("/api/predict-csv", files=files)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(classify.call_args.args[0].comments, ["synthetic text"])

    def test_csv_rejects_large_wire_body_before_multipart_parsing(self):
        response = self.client.post(
            "/api/inspect-csv", content=b"x" * (6 * 1024 * 1024),
            headers={"content-type": "multipart/form-data"},
        )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_predict_rejects_large_wire_body_before_validation(self):
        response = self.client.post("/api/predict", json={"text": "synthetic-marker" * 3000})
        self.assertEqual(response.status_code, 413)
        self.assertNotIn("synthetic-marker", response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_csv_whitespace_padded_headers(self) -> None:
        """Verify CSV with whitespace in headers normalizes correctly for columns and preview."""
        csv_content = "  id  ,  binh_luan  ,  author  \n1,San pham rat tot,user1\n2,Tuyet voi,user2\n"
        files = {"file": ("spaces.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
        resp = self.client.post("/api/inspect-csv", files=files)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["columns"], ["id", "binh_luan", "author"])
        self.assertEqual(data["detected_text_column"], "binh_luan")
        self.assertEqual(data["row_count"], 2)
        # Preview rows keys must be normalized
        self.assertEqual(list(data["preview_rows"][0].keys()), ["id", "binh_luan", "author"])

    def test_csv_rejects_duplicate_headers(self) -> None:
        """Verify CSV containing duplicate normalized headers is rejected with HTTP 400."""
        csv_content = "synthetic-marker, Synthetic-Marker ,author\n1,hello,user1\n"
        files = {"file": ("dups.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
        resp = self.client.post("/api/inspect-csv", files=files)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("trùng lặp", resp.json()["detail"].lower())
        self.assertNotIn("synthetic-marker", resp.text.lower())

    def test_csv_rejects_blank_header(self) -> None:
        """Verify CSV containing empty or blank column header is rejected with HTTP 400."""
        csv_content = "id,,author\n1,comment,user1\n"
        files = {"file": ("blank.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
        resp = self.client.post("/api/inspect-csv", files=files)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("tiêu đề rỗng", resp.json()["detail"].lower())

    @patch("backend.routers.predict.get_classifier")
    def test_deterministic_missing_checkpoint_503(self, mock_get_classifier) -> None:
        """Verify structured 503 is returned when model weights are missing."""
        mock_get_classifier.side_effect = HTTPException(
            status_code=503,
            detail={
                "error": "ModelWeightsUnavailable",
                "message": "PhoBERT checkpoint directory is missing required files.",
                "missing_files": ["model.safetensors"],
            },
        )
        resp = self.client.post("/api/predict", json={"text": "Bình luận thử nghiệm"})
        self.assertEqual(resp.status_code, 503)
        data = resp.json()["detail"]
        self.assertEqual(data["error"], "ModelWeightsUnavailable")
        self.assertIn("model.safetensors", data["missing_files"])

    @patch("backend.routers.predict.get_classifier")
    def test_deterministic_predict_contract_with_mock(self, mock_get_classifier) -> None:
        """Verify single prediction schema and heuristic contract independently of local checkpoint files."""
        mock_classifier = MagicMock()
        mock_classifier.predict.return_value = InferenceResult(
            comment="Sản phẩm rất tốt 👍",
            segmented_comment="Sản_phẩm rất tốt 👍",
            predicted_label="positive",
            confidence=0.9625,
            probabilities={"positive": 0.9625, "negative": 0.0125, "neutral": 0.0150, "toxic": 0.0100},
            heuristic_signals={
                "has_emoji": True,
                "has_no_diacritics": False,
                "has_slang": False,
                "has_profanity": False,
                "is_short": True,
                "word_len": 4,
            },
            latency_ms=14.5,
        )
        mock_get_classifier.return_value = mock_classifier

        resp = self.client.post("/api/predict", json={"text": "Sản phẩm rất tốt 👍"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["predicted_label"], "positive")
        self.assertEqual(data["confidence"], 0.9625)
        self.assertEqual(data["segmented_text"], "Sản_phẩm rất tốt 👍")
        self.assertTrue(data["heuristic_signals"]["has_emoji"])
        self.assertFalse(data["heuristic_signals"]["has_no_diacritics"])
        self.assertEqual(data["heuristic_signals"]["word_len"], 4)

    def test_real_get_classifier_missing_checkpoint_branch(self) -> None:
        """Verify real get_classifier helper detects missing files and raises HTTP 503 without mocking get_classifier."""
        import tempfile
        from backend.routers.predict import get_classifier
        import backend.routers.predict as predict_module

        with tempfile.TemporaryDirectory() as empty_temp_dir:
            orig_classifier = predict_module._classifier
            try:
                with self.assertRaises(HTTPException) as ctx:
                    get_classifier(model_dir=empty_temp_dir)

                self.assertEqual(ctx.exception.status_code, 503)
                detail = ctx.exception.detail
                self.assertIsInstance(detail, dict)
                self.assertEqual(detail["error"], "ModelWeightsUnavailable")
                required_assets = {"model.safetensors", "config.json", "vocab.txt", "bpe.codes", "tokenizer_config.json"}
                missing_set = set(detail["missing_files"])
                self.assertTrue(required_assets.issubset(missing_set))
            finally:
                predict_module._classifier = orig_classifier


if __name__ == "__main__":
    unittest.main()
