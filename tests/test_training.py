"""Tests for the simulated training data and anomaly scores."""

import math
import unittest

from sklearn.ensemble import IsolationForest

from train_model import build_dataset


class TrainingTests(unittest.TestCase):
    def test_same_seed_generates_same_data(self):
        self.assertEqual(build_dataset(12, 0.25, 123), build_dataset(12, 0.25, 123))

    def test_normal_training_data_has_no_anomaly_labels(self):
        features, labels = build_dataset(20, 0.0, 42)
        self.assertEqual(len(features), 20)
        self.assertTrue(all(len(row) == 3 for row in features))
        self.assertTrue(all(label == 0 for label in labels))

    def test_trained_model_returns_finite_anomaly_scores(self):
        features, _ = build_dataset(80, 0.0, 42)
        model = IsolationForest(n_estimators=20, contamination=0.05, random_state=42)
        model.fit(features)
        scores = -model.decision_function(features[:3])
        self.assertEqual(len(scores), 3)
        self.assertTrue(all(math.isfinite(score) for score in scores))


if __name__ == "__main__":
    unittest.main()
