"""Tests for the Flask prediction endpoint."""

import random
import unittest

from sklearn.ensemble import IsolationForest

from app import create_app
from simulate_stream import generate_item
from train_model import build_dataset


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        features, _ = build_dataset(80, anomaly_rate=0.0, seed=42)
        model = IsolationForest(n_estimators=20, contamination=0.05, random_state=42)
        model.fit(features)
        cls.app = create_app(model)
        cls.client = cls.app.test_client()

    def setUp(self):
        self.readings, _ = generate_item(random.Random(7), item_number=1, anomaly_rate=0.0)

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"status": "ok"})

    def test_successful_prediction_is_logged(self):
        with self.assertLogs(self.app.logger, level="INFO") as records:
            response = self.client.post("/predict", json={"readings": self.readings})

        self.assertEqual(response.status_code, 200)
        message = records.output[0]
        self.assertIn("item_id=ITEM-00001", message)
        self.assertIn("score=", message)
        self.assertIn("duration_ms=", message)

    def test_returns_anomaly_score(self):
        response = self.client.post("/predict", json={"readings": self.readings})
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result["item_id"], "ITEM-00001")
        self.assertIsInstance(result["anomaly_score"], float)
        self.assertEqual(result["is_anomaly"], result["anomaly_score"] > 0)

    def test_rejects_missing_json(self):
        response = self.client.post("/predict", data="invalid")
        self.assertEqual(response.status_code, 400)

    def test_rejects_incomplete_item(self):
        response = self.client.post("/predict", json={"readings": self.readings[:4]})
        self.assertEqual(response.status_code, 400)

    def test_rejects_mixed_items(self):
        self.readings[-1]["item_id"] = "ITEM-00002"
        response = self.client.post("/predict", json={"readings": self.readings})
        self.assertEqual(response.status_code, 400)

    def test_rejects_non_numeric_sensor_value(self):
        self.readings[0]["temperature_c"] = "hot"
        response = self.client.post("/predict", json={"readings": self.readings})
        self.assertEqual(response.status_code, 400)

    def test_rejects_boolean_sensor_value(self):
        self.readings[0]["humidity_pct"] = True
        response = self.client.post("/predict", json={"readings": self.readings})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
