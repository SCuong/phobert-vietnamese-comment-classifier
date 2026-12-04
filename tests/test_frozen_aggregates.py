import json
import unittest

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.config import default_config


class FrozenAggregateTests(unittest.TestCase):
    def test_reported_metrics_reconcile_without_row_level_data(self):
        path = default_config.metrics_dir / "final_test_metrics.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(report["test_frozen"])
        test_rows = report["split_provenance"]["test_rows"]
        self.assertEqual(test_rows, 739)
        for model in ("baseline_test_metrics", "phobert_test_metrics"):
            with self.subTest(model=model):
                record = report[model]
                counts = np.asarray(record["confusion_matrix_raw"]).flatten()
                actual = np.repeat(np.repeat(np.arange(4), 4), counts)
                predicted = np.repeat(np.tile(np.arange(4), 4), counts)
                self.assertEqual(len(actual), test_rows)
                self.assertAlmostEqual(record["accuracy"], accuracy_score(actual, predicted), places=4)
                self.assertAlmostEqual(record["macro_f1_raw"], f1_score(actual, predicted, average="macro"))
                self.assertAlmostEqual(record["macro_precision"],
                                       precision_score(actual, predicted, average="macro"), places=4)
                self.assertAlmostEqual(record["macro_recall"],
                                       recall_score(actual, predicted, average="macro"), places=4)
