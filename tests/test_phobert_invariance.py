"""
Unit and correctness tests for PhoBERT training, data pipeline, and validation invariants.
Phase vn-social-005.
"""

import unittest
from pathlib import Path
import pandas as pd

from src.config import default_config
from src.data import create_leak_free_split, load_dataset
from src.preprocess import segment_vietnamese
from src.utils import load_json


class TestPhoBERTInvariance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = default_config
        if not cls.config.raw_data_file.is_file():
            raise unittest.SkipTest("Licensed local corpus not available; see data/README.md.")
        cls.raw_df = load_dataset(cls.config.raw_data_file)
        cls.train_df, cls.val_df, cls.test_df, cls.manifest = create_leak_free_split(
            cls.raw_df, cls.config
        )

    def test_canonical_split_fingerprint_and_row_counts(self):
        """Verify canonical split fingerprint and exact row counts."""
        expected_fp = "0dbca436b68ca937f3eee0535d766599501bb85e72b95bf0058d5fd1a75e9a10"
        actual_fp = self.manifest["split_fingerprint"]["assignment_sha256"]
        self.assertEqual(actual_fp, expected_fp, "Canonical fingerprint mismatch!")
        self.assertEqual(len(self.train_df), 3422, "Train rows must be 3422.")
        self.assertEqual(len(self.val_df), 735, "Validation rows must be 735.")
        self.assertEqual(len(self.test_df), 739, "Test rows must be 739.")

    def test_pyvi_segmentation_determinism(self):
        """Verify deterministic PyVi syllable compounding before PhoBERT tokenization."""
        text = "Video này quá hay ! Cảm ơn bạn rất nhiều"
        segmented = segment_vietnamese(text)
        self.assertIn("Cảm_ơn", segmented)
        # Idempotency / determinism
        self.assertEqual(segmented, segment_vietnamese(text))

    def test_category_metadata_not_in_features(self):
        """Verify category column is never used as input feature in PhoBERT dataset."""
        from src.phobert import CommentDataset
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.config.phobert_checkpoint, use_fast=False)
        labels = [self.config.label2id[l] for l in self.val_df["label"][:10]]
        dataset = CommentDataset(
            comments=self.val_df["comment"][:10].tolist(),
            labels=labels,
            tokenizer=tokenizer,
            max_length=self.config.max_length,
        )
        sample = dataset[0]
        self.assertIn("input_ids", sample)
        self.assertIn("attention_mask", sample)
        self.assertIn("labels", sample)
        self.assertNotIn("category", sample)

    def test_label_mappings_bidirectional_consistency(self):
        """Verify label2id and id2label are exact inverses covering all 4 classes."""
        self.assertEqual(len(self.config.labels), 4)
        for lbl in self.config.labels:
            idx = self.config.label2id[lbl]
            self.assertEqual(self.config.id2label[idx], lbl)

    def test_phobert_validation_metrics_artifact_if_present(self):
        """If phobert_metrics.json exists, verify invariants on metrics and supports."""
        metrics_path = self.config.metrics_dir / "phobert_metrics.json"
        if not metrics_path.exists():
            self.skipTest("phobert_metrics.json has not been generated yet.")

        data = load_json(metrics_path)
        val_metrics = data["validation_metrics"]
        self.assertEqual(val_metrics["val_total_support"], 735)

        # Per-class support sum == 735
        per_class = data["per_class_metrics"]
        total_support = sum(per_class[k]["support"] for k in per_class)
        self.assertEqual(total_support, 735)

        # Raw confusion matrix sum == 735
        cm_raw = data["confusion_matrix_raw"]
        cm_sum = sum(sum(row) for row in cm_raw)
        self.assertEqual(cm_sum, 735)

        # Baseline reference is strictly preserved
        comp = data["comparison_with_baseline"]
        self.assertEqual(comp["baseline_val_macro_f1"], 0.7892)
        self.assertEqual(comp["baseline_val_accuracy"], 0.7905)


if __name__ == "__main__":
    unittest.main()
