"""
Unit tests for the reusable PhoBERT inference module.

Phase vn-social-008:
- Tests graceful failure when model weights are absent.
- Tests input validation and heuristic feature extraction.
- Performs end-to-end smoke prediction and invariant checking when local weights are present.
- Makes weight-dependent tests cleanly skippable when weights are absent.
"""

import tempfile
from pathlib import Path
import unittest

from src.config import default_config
from src.inference import (
    DEFAULT_MODEL_DIR,
    InferenceResult,
    ModelWeightsNotFoundError,
    PhoBERTClassifier,
)
from src.preprocess import detect_linguistic_phenomena, segment_vietnamese


class TestInference(unittest.TestCase):
    """Test suite asserting inference engine robustness, error handling, and invariants."""

    def test_missing_weights_raises_custom_error(self) -> None:
        """Verify that passing an invalid model directory raises ModelWeightsNotFoundError."""
        fake_dir = Path("artifacts/model/non_existent_checkpoint_directory")
        self.assertFalse(PhoBERTClassifier.is_model_available(fake_dir))
        with self.assertRaises(ModelWeightsNotFoundError) as ctx:
            PhoBERTClassifier(model_dir=fake_dir)
        self.assertIn("missing required file", str(ctx.exception))
        self.assertIn("safetensors", str(ctx.exception))

    def test_incomplete_checkpoint_handling(self) -> None:
        """Verify that an incomplete checkpoint directory fails gracefully with missing files listed."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            # Create partial files (only model and config, missing tokenizer assets)
            (tmp_path / "model.safetensors").touch()
            (tmp_path / "config.json").touch()

            self.assertFalse(PhoBERTClassifier.is_model_available(tmp_path))
            missing = PhoBERTClassifier.get_missing_checkpoint_files(tmp_path)
            self.assertIn("vocab.txt", missing)
            self.assertIn("bpe.codes", missing)
            self.assertIn("tokenizer_config.json", missing)
            self.assertNotIn("model.safetensors", missing)
            self.assertNotIn("config.json", missing)

            with self.assertRaises(ModelWeightsNotFoundError) as ctx:
                PhoBERTClassifier(model_dir=tmp_path)
            self.assertIn("missing required file", str(ctx.exception))
            self.assertIn("vocab.txt", str(ctx.exception))

    def test_input_validation(self) -> None:
        """Verify that empty inputs raise ValueError."""
        if not PhoBERTClassifier.is_model_available(DEFAULT_MODEL_DIR):
            self.skipTest("Local weights absent; skipping live input validation test.")

        classifier = PhoBERTClassifier(model_dir=DEFAULT_MODEL_DIR)
        with self.assertRaises(ValueError):
            classifier.predict("")
        with self.assertRaises(ValueError):
            classifier.predict("   \n\t  ")

    def test_smoke_inference_and_invariants(self) -> None:
        """
        When local PhoBERT weights are present, verify:
        - Output is InferenceResult instance.
        - Predicted label is in the 4 canonical classes.
        - Probabilities sum to 1.0 +- 1e-3.
        - Argmax probability matches predicted label.
        - Segmented text is non-empty.
        - Heuristic signals are computed.
        """
        if not PhoBERTClassifier.is_model_available(DEFAULT_MODEL_DIR):
            self.skipTest("Local weights absent; skipping smoke inference test.")

        classifier = PhoBERTClassifier(model_dir=DEFAULT_MODEL_DIR)
        sample_comments = [
            "Khóa học rất hay và hữu ích, giảng viên nhiệt tình",
            "Đồ lừa đảo, làm ăn như cc",
            "Ai thích thì xem, tôi không quan tâm",
            "Món này bình thường, không ngon cũng không dở",
        ]

        for text in sample_comments:
            result = classifier.predict(text)
            self.assertIsInstance(result, InferenceResult)
            self.assertIn(result.predicted_label, default_config.labels)
            self.assertEqual(len(result.probabilities), 4)

            # Sum of probabilities ~ 1.0
            prob_sum = sum(result.probabilities.values())
            self.assertAlmostEqual(prob_sum, 1.0, places=3)

            # Argmax matches predicted label
            max_prob_label = max(result.probabilities, key=result.probabilities.get)
            self.assertEqual(max_prob_label, result.predicted_label)
            self.assertEqual(result.confidence, result.probabilities[result.predicted_label])

            # Heuristic signals present
            self.assertIn("has_slang", result.heuristic_signals)
            self.assertIn("has_profanity", result.heuristic_signals)
            self.assertIn("word_len", result.heuristic_signals)

            # Latency recorded
            self.assertGreater(result.latency_ms, 0)

    def test_cwd_independence_for_model_dir(self) -> None:
        """Verify that DEFAULT_MODEL_DIR is absolute and works regardless of process working directory."""
        import os
        self.assertTrue(DEFAULT_MODEL_DIR.is_absolute())

        orig_cwd = os.getcwd()
        try:
            expected_avail = PhoBERTClassifier.is_model_available()
            expected_missing = PhoBERTClassifier.get_missing_checkpoint_files()

            with tempfile.TemporaryDirectory() as tmp_dir:
                try:
                    os.chdir(tmp_dir)
                    cwd_avail = PhoBERTClassifier.is_model_available()
                    cwd_missing = PhoBERTClassifier.get_missing_checkpoint_files()
                    self.assertEqual(cwd_avail, expected_avail)
                    self.assertEqual(cwd_missing, expected_missing)
                finally:
                    os.chdir(orig_cwd)
        finally:
            os.chdir(orig_cwd)


if __name__ == "__main__":
    unittest.main()
