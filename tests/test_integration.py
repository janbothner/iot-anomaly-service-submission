"""Integration tests for simulated items, preprocessing and the Flask API."""

import random
import unittest

from sklearn.ensemble import IsolationForest

from app import create_app
from simulate_stream import generate_item
from train_model import build_dataset


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        training_features, _ = build_dataset(500, anomaly_rate=0.0, seed=42)
        model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
        model.fit(training_features)
        cls.client = create_app(model).test_client()

    def test_normal_item_through_api(self):
        readings, simulated_anomaly = generate_item(random.Random(42), 1, anomaly_rate=0.0)
        response = self.client.post("/predict", json={"readings": readings})

        self.assertFalse(simulated_anomaly)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["item_id"], "ITEM-00001")
        self.assertFalse(response.get_json()["is_anomaly"])

    def test_anomalous_item_through_api(self):
        readings, simulated_anomaly = generate_item(random.Random(42), 2, anomaly_rate=1.0)
        response = self.client.post("/predict", json={"readings": readings})

        self.assertTrue(simulated_anomaly)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["item_id"], "ITEM-00002")
        self.assertTrue(response.get_json()["is_anomaly"])


if __name__ == "__main__":
    unittest.main()
