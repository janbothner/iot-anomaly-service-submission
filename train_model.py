"""Train and evaluate a simple anomaly detector using simulated sensor data."""

import pickle
import random
from pathlib import Path

from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score

from features import extract_features
from simulate_stream import generate_item

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "model.pkl"


def build_dataset(item_count, anomaly_rate, seed):
    """Return item features and known labels from independent simulated items."""
    rng = random.Random(seed)
    features = []
    labels = []
    for item_number in range(1, item_count + 1):
        readings, is_anomaly = generate_item(rng, item_number, anomaly_rate)
        features.append(extract_features(readings))
        labels.append(int(is_anomaly))
    return features, labels


def main():
    training_features, _ = build_dataset(500, anomaly_rate=0.0, seed=42)
    test_features, test_labels = build_dataset(200, anomaly_rate=0.2, seed=2026)

    model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
    model.fit(training_features)

    predictions = [int(result == -1) for result in model.predict(test_features)]
    precision = precision_score(test_labels, predictions, zero_division=0)
    recall = recall_score(test_labels, predictions, zero_division=0)
    f1 = f1_score(test_labels, predictions, zero_division=0)
    false_positives = sum(actual == 0 and predicted == 1 for actual, predicted in zip(test_labels, predictions))
    false_negatives = sum(actual == 1 and predicted == 0 for actual, predicted in zip(test_labels, predictions))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model, model_file)

    print("Training: 500 normal simulated items")
    print(f"Test: 200 separate simulated items ({sum(test_labels)} anomalous)")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1-score: {f1:.3f}")
    print(f"False positives: {false_positives}")
    print(f"False negatives: {false_negatives}")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
