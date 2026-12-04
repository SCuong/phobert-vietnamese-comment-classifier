import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

from src.evaluate import evaluate_baseline_test
from src.config import Config
from src.data import create_leak_free_split, load_dataset


class SyntheticPipelineTests(unittest.TestCase):
    def test_grouped_split_is_reproducible_and_baseline_uses_only_comment(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)
            config = Config(artifacts_dir=target, metrics_dir=target, model_dir=target, figures_dir=target)
            rows = [
                (f'{stem} chi tiết giả {i}', name, f'fixture-{i}')
                for name, stem, count in [
                    ('positive', 'rất hữu ích', 40), ('negative', 'không hiệu quả', 38),
                    ('neutral', 'đang chờ', 36), ('toxic', 'câu giả kiểm thử', 34)
                ]
                for i in range(count)
            ]
            rows.append((rows[0][0].upper(), 'positive', 'duplicate'))
            data_path = target / 'fixture.csv'
            pd.DataFrame(rows, columns=['comment', 'label', 'category']).to_csv(data_path, index=False)
            frame = load_dataset(data_path)
            train, validation, test, manifest = create_leak_free_split(frame, config)
            repeated = create_leak_free_split(frame, config)
            self.assertEqual(manifest['split_fingerprint'], repeated[-1]['split_fingerprint'])
            self.assertEqual(sum(map(len, (train, validation, test))), len(rows))
            self.assertTrue(set(train.norm_comment).isdisjoint(test.norm_comment))
            self.assertEqual(set(test.label), set(config.labels))
            model = make_pipeline(TfidfVectorizer(), LogisticRegression(random_state=42))
            model.fit(train.comment, train.label)
            predicted = model.predict(test.comment)
            self.assertEqual(confusion_matrix(test.label, predicted, labels=config.labels).sum(), len(test))
            self.assertGreater(f1_score(test.label, predicted, average='macro'), 0.5)

class BaselineProbabilityTieTests(unittest.TestCase):
    def test_test_evaluation_preserves_predict_for_tied_probabilities(self):
        from src.config import default_config

        classifier = Mock()
        classifier.classes_ = np.array(["negative", "neutral", "positive", "toxic"])
        classifier.predict.return_value = np.array(["neutral"])
        classifier.predict_proba.return_value = np.array([[0.25, 0.25, 0.25, 0.25]])
        test = pd.DataFrame({"comment": ["Dữ liệu tạo riêng"], "label": ["neutral"]})

        metrics, decisions, _ = evaluate_baseline_test(classifier, test, default_config)
        self.assertEqual(decisions, ["neutral"])
        self.assertEqual(metrics["accuracy"], 1.0)

        classifier.predict_proba.return_value = np.array([[0.7, 0.1, 0.1, 0.1]])
        with self.assertRaisesRegex(ValueError, "argmax"):
            evaluate_baseline_test(classifier, test, default_config)
