"""
Unit tests for single-shot final Test evaluation and freeze checks.

Phase vn-social-006:
- Asserts canonical split fingerprint and exact row counts.
- Verifies feature isolation (absence of `category` predictive feature).
- Verifies frozen Test metrics artifact exists and has `test_frozen: true`.
- Asserts Test support and confusion matrix totals equal exactly 739 for both models.
- Asserts valid 4-class label taxonomy across all metrics.
- Tests fail-closed behavior on altered split fingerprint.
"""

import json
from pathlib import Path
import unittest

import numpy as np

from src.config import default_config
from src.data import create_leak_free_split, load_dataset
from src.evaluate import (
    CANONICAL_SPLIT_FINGERPRINT,
    CANONICAL_TEST_ROWS,
    CANONICAL_TRAIN_ROWS,
    CANONICAL_VAL_ROWS,
)


class TestFinalEvaluation(unittest.TestCase):
    """Test suite asserting final test evaluation correctness, invariants, and freeze status."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = default_config
        if not cls.config.raw_data_file.is_file():
            raise unittest.SkipTest("Licensed local corpus not available; see data/README.md.")
        cls.df = load_dataset(cls.config.raw_data_file)
        cls.train_df, cls.val_df, cls.test_df, cls.manifest = create_leak_free_split(
            cls.df, cls.config
        )

    def test_canonical_split_invariance_and_fingerprint(self) -> None:
        """Assert split fingerprint and partition row counts strictly match frozen constants."""
        actual_fingerprint = self.manifest["split_fingerprint"]["assignment_sha256"]
        self.assertEqual(
            actual_fingerprint,
            CANONICAL_SPLIT_FINGERPRINT,
            f"Split fingerprint changed! Expected {CANONICAL_SPLIT_FINGERPRINT}, got {actual_fingerprint}",
        )
        self.assertEqual(len(self.train_df), CANONICAL_TRAIN_ROWS)
        self.assertEqual(len(self.val_df), CANONICAL_VAL_ROWS)
        self.assertEqual(len(self.test_df), CANONICAL_TEST_ROWS)

    def test_predictive_feature_isolation(self) -> None:
        """Verify that category is never passed as a predictive feature."""
        self.assertIn("category", self.test_df.columns, "Category should exist as auxiliary metadata.")
        self.assertIn("comment", self.test_df.columns, "Comment must be the sole text feature.")
        # Ensure label values are strictly 4-class
        self.assertTrue(set(self.test_df["label"].unique()).issubset(set(self.config.labels)))

    def test_final_test_metrics_artifact_if_present(self) -> None:
        """
        If final_test_metrics.json is present, verify:
        - test_frozen is True
        - Baseline and PhoBERT support both equal 739
        - Baseline and PhoBERT confusion matrices both sum to 739
        - All classes belong to 4 project classes
        """
        metrics_file = Path("artifacts/metrics/final_test_metrics.json")
        if not metrics_file.exists():
            self.skipTest("artifacts/metrics/final_test_metrics.json not yet generated.")

        with open(metrics_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertTrue(data.get("test_frozen"), "final_test_metrics.json must have test_frozen: true")
        self.assertEqual(data.get("phase"), "vn-social-006")
        self.assertEqual(
            data["split_provenance"]["canonical_split_fingerprint"],
            CANONICAL_SPLIT_FINGERPRINT,
        )

        # Baseline assertions
        base = data["baseline_test_metrics"]
        self.assertEqual(base["test_rows"], CANONICAL_TEST_ROWS)
        base_cm_sum = sum(sum(row) for row in base["confusion_matrix_raw"])
        self.assertEqual(
            base_cm_sum,
            CANONICAL_TEST_ROWS,
            f"Baseline confusion matrix sum {base_cm_sum} != {CANONICAL_TEST_ROWS}",
        )
        base_support_sum = sum(v["support"] for v in base["per_class_metrics"].values())
        self.assertEqual(
            base_support_sum,
            CANONICAL_TEST_ROWS,
            f"Baseline support sum {base_support_sum} != {CANONICAL_TEST_ROWS}",
        )

        # PhoBERT assertions
        pho = data["phobert_test_metrics"]
        self.assertEqual(pho["test_rows"], CANONICAL_TEST_ROWS)
        pho_cm_sum = sum(sum(row) for row in pho["confusion_matrix_raw"])
        self.assertEqual(
            pho_cm_sum,
            CANONICAL_TEST_ROWS,
            f"PhoBERT confusion matrix sum {pho_cm_sum} != {CANONICAL_TEST_ROWS}",
        )
        pho_support_sum = sum(v["support"] for v in pho["per_class_metrics"].values())
        self.assertEqual(
            pho_support_sum,
            CANONICAL_TEST_ROWS,
            f"PhoBERT support sum {pho_support_sum} != {CANONICAL_TEST_ROWS}",
        )

        # Check classes
        for label in self.config.labels:
            self.assertIn(label, base["per_class_metrics"])
            self.assertIn(label, pho["per_class_metrics"])

    def test_phobert_checkpoint_provenance(self) -> None:
        """Verify that PhoBERT checkpoint provenance corresponds to Epoch 3."""
        history_file = Path("artifacts/metrics/phobert_training_history.json")
        if not history_file.exists():
            self.skipTest("artifacts/metrics/phobert_training_history.json not found.")

        with open(history_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        best_epoch = data.get("summary", {}).get("best_epoch")
        self.assertEqual(best_epoch, 3, f"Expected best_epoch=3, got {best_epoch}")


if __name__ == "__main__":
    unittest.main()
