import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from backend.main import app


class ReleaseBoundaryTests(unittest.TestCase):
    def test_rejected_input_stays_out_of_error_response(self):
        sentinel = "synthetic-private-marker-057"
        response = self.client.post("/api/predict", json={'text': {'private_marker': sentinel}})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn(sentinel, response.text)
        self.assertEqual(response.json()["detail"][0]["loc"], ["body", "text"])

    def setUp(self):
        self.client = TestClient(app)

    @patch('backend.routers.predict.get_classifier')
    def test_batch_rejects_oversized_comments_before_model_load(self, load):
        res = self.client.post('/api/predict-batch', json={'comments': ['x' * 2001]})
        self.assertEqual(res.status_code, 422)
        load.assert_not_called()

    @patch('backend.routers.predict.get_classifier')
    def test_csv_rejects_overlong_comment_before_model_load(self, load):
        res = self.client.post('/api/predict-csv',
                               files={'file': ('test.csv', 'comment\n' + 'x' * 2001)})
        self.assertEqual(res.status_code, 400)
        load.assert_not_called()

    def test_csv_rejects_malformed_quoting_and_extra_cells(self):
        for text in ('comment\n"incomplete', 'comment\nreview,unexpected'):
            with self.subTest(text=text):
                res = self.client.post('/api/inspect-csv', files={'file': ('test.csv', text)})
                self.assertEqual(res.status_code, 400)

    @patch('backend.routers.predict.get_classifier')
    def test_prediction_failure_does_not_return_internal_exception(self, load):
        load.return_value = Mock()
        load.return_value.predict.side_effect = RuntimeError('internal marker')
        res = self.client.post('/api/predict', json={'text': 'Một ví dụ giả'})
        self.assertEqual(res.status_code, 500)
        self.assertNotIn('internal marker', res.text)
