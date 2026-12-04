"""
Regression tests for baseline probability and class-order mapping invariance.
Phase vn-social-004.
"""

import unittest
import numpy as np
import joblib

from src.config import default_config
from src.data import create_leak_free_split, load_dataset
from src.utils import load_json


class TestProbabilityMappingInvariance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = default_config
        cls.model_path = cls.config.model_dir / "tfidf_logistic_baseline.joblib"
        cls.metrics_path = cls.config.metrics_dir / "baseline_metrics.json"

        # Load canonical validation partition
        if not cls.config.raw_data_file.is_file():
            raise unittest.SkipTest("Licensed local corpus not available; see data/README.md.")
        df = load_dataset(cls.config.raw_data_file)
        _, cls.val_df, _, manifest = create_leak_free_split(df, cls.config)

        # Assert canonical fingerprint
        expected_fp = "0dbca436b68ca937f3eee0535d766599501bb85e72b95bf0058d5fd1a75e9a10"
        assert manifest["split_fingerprint"]["assignment_sha256"] == expected_fp
        assert len(cls.val_df) == 735

        # Load fitted pipeline
        assert cls.model_path.exists(), f"Model artifact not found at {cls.model_path}"
        cls.pipeline = joblib.load(cls.model_path)

    def test_classifier_classes_lexicographical_order(self):
        """Verify classifier_classes is lexicographical and differs from config.labels."""
        classifier_classes = [str(c) for c in self.pipeline.classes_]
        self.assertEqual(
            classifier_classes,
            ["negative", "neutral", "positive", "toxic"],
            "Fitted classifier classes order must be lexicographical.",
        )
        self.assertNotEqual(
            classifier_classes,
            self.config.labels,
            "classifier_classes unexpectedly equals config.labels (precondition for test).",
        )

    def test_probability_argmax_equals_predict_for_all_validation_samples(self):
        """Verify for all 735 validation samples: argmax(predict_proba) == predict()."""
        classifier_classes = [str(c) for c in self.pipeline.classes_]
        y_pred = self.pipeline.predict(self.val_df["comment"]).tolist()
        y_prob = self.pipeline.predict_proba(self.val_df["comment"])

        self.assertEqual(len(y_pred), 735)
        self.assertEqual(len(y_prob), 735)

        for i in range(len(self.val_df)):
            p_row = y_prob[i]
            # Probabilities sum to 1.0 within float tolerance
            self.assertAlmostEqual(float(sum(p_row)), 1.0, places=4)
            # Argmax matches predicted label
            argmax_cls = classifier_classes[int(np.argmax(p_row))]
            self.assertEqual(
                argmax_cls,
                y_pred[i],
                f"Mismatch at sample {i}: argmax '{argmax_cls}' != pred '{y_pred[i]}'",
            )

    def test_wrong_mapping_fails_invariant(self):
        """Verify that pairing predict_proba with config.labels fails on validation data."""
        y_pred = self.pipeline.predict(self.val_df["comment"]).tolist()
        y_prob = self.pipeline.predict_proba(self.val_df["comment"])

        mismatches = 0
        for i in range(len(self.val_df)):
            wrong_cls = self.config.labels[int(np.argmax(y_prob[i]))]
            if wrong_cls != y_pred[i]:
                mismatches += 1

        self.assertGreater(
            mismatches,
            0,
            "Bug regression check: pairing predict_proba with config.labels should cause mismatches.",
        )

    def test_baseline_core_metrics_unchanged(self):
        """Verify baseline core metrics remain strictly identical to frozen benchmark."""
        self.assertTrue(self.metrics_path.exists(), f"Metrics file missing at {self.metrics_path}")
        metrics_data = load_json(self.metrics_path)

        val_metrics = metrics_data["validation_metrics"]
        self.assertEqual(val_metrics["macro_f1"], 0.7892)
        self.assertAlmostEqual(val_metrics["macro_f1_raw"], 0.7891686372735252, places=6)
        self.assertEqual(val_metrics["accuracy"], 0.7905)
        self.assertEqual(val_metrics["val_total_support"], 735)
        self.assertEqual(
            metrics_data["classifier_classes"],
            ["negative", "neutral", "positive", "toxic"],
        )


if __name__ == "__main__":
    unittest.main()
