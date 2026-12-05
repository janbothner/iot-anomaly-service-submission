"""Serve the anomaly detection model through a local REST API."""

import logging
import math
import pickle
from time import perf_counter

from flask import Flask, jsonify, request

from features import SENSOR_FIELDS, extract_features
from simulate_stream import READINGS_PER_ITEM
from train_model import MODEL_PATH


def create_app(model):
    """Create a Flask application with a trained anomaly detection model."""
    app = Flask(__name__)
    app.logger.setLevel(logging.INFO)

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.post("/predict")
    def predict():
        start_time = perf_counter()
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("readings"), list):
            return jsonify(error="Expected JSON with a 'readings' list."), 400

        readings = payload["readings"]
        if len(readings) != READINGS_PER_ITEM or not all(isinstance(row, dict) for row in readings):
            return jsonify(error=f"Expected {READINGS_PER_ITEM} sensor readings."), 400

        for reading in readings:
            if not isinstance(reading.get("item_id"), str) or not reading["item_id"].strip():
                return jsonify(error="Each reading needs a non-empty item_id."), 400

            for field in SENSOR_FIELDS:
                value = reading.get(field)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    return jsonify(error=f"'{field}' must be a finite number."), 400

        try:
            features = extract_features(readings)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

        # Invert scikit-learn's decision score: values above zero indicate anomalies.
        anomaly_score = float(-model.decision_function([features])[0])
        app.logger.info(
            "Prediction item_id=%s anomaly=%s score=%.6f duration_ms=%.2f",
            readings[0]["item_id"],
            anomaly_score > 0,
            anomaly_score,
            (perf_counter() - start_time) * 1000,
        )
        return jsonify(
            item_id=readings[0]["item_id"],
            anomaly_score=round(anomaly_score, 6),
            is_anomaly=anomaly_score > 0,
        )

    return app


if __name__ == "__main__":
    if not MODEL_PATH.is_file():
        raise SystemExit("Model not found. Run train_model.py first.")

    # Pickle is safe here only when the model file comes from our own training script.
    with MODEL_PATH.open("rb") as model_file:
        trained_model = pickle.load(model_file)

    create_app(trained_model).run(host="127.0.0.1", port=5000, debug=False)
