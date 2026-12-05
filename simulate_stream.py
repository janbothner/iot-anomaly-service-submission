"""Generate a continuous stream of simulated factory sensor readings."""

import argparse
import json
import random
import time
from datetime import datetime, timezone
from urllib.error import URLError
from urllib.request import Request, urlopen


READINGS_PER_ITEM = 5


def generate_item(rng, item_number, anomaly_rate=0.1):
    """Return sensor readings and the known simulated anomaly label."""
    is_anomaly = rng.random() < anomaly_rate
    affected_sensor = rng.choice(("temperature", "humidity", "sound")) if is_anomaly else None
    readings = []

    for reading_number in range(1, READINGS_PER_ITEM + 1):
        temperature = rng.gauss(45, 1.5)
        humidity = rng.gauss(50, 3)
        sound = rng.gauss(70, 2)

        if affected_sensor == "temperature":
            temperature += 15
        elif affected_sensor == "humidity":
            humidity += 25
        elif affected_sensor == "sound":
            sound += 20

        readings.append({
            "item_id": f"ITEM-{item_number:05d}",
            "reading_number": reading_number,
            "temperature_c": round(temperature, 2),
            "humidity_pct": round(humidity, 2),
            "sound_db": round(sound, 2),
        })

    # The simulated label is kept out of the sensor readings.
    return readings, is_anomaly


def send_prediction(readings, api_url):
    """Post a completed item's readings to the prediction API."""
    body = json.dumps({"readings": readings}).encode("utf-8")
    request = Request(
        api_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=5) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description="Simulate IoT sensor readings.")
    parser.add_argument("--items", type=int, default=0, help="Number of items (0 = continuous).")
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between readings.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for reproducible measurements.")
    parser.add_argument("--anomaly-rate", type=float, default=0.1, help="Fraction of anomalous items.")
    parser.add_argument("--api-url", help="Optional URL to request predictions after each item.")
    args = parser.parse_args()

    if args.items < 0 or args.interval < 0 or not 0 <= args.anomaly_rate <= 1:
        parser.error("Items and interval must not be negative; anomaly rate must be between 0 and 1.")

    rng = random.Random(args.seed)
    item_number = 1

    try:
        while args.items == 0 or item_number <= args.items:
            readings, _ = generate_item(rng, item_number, args.anomaly_rate)
            for reading in readings:
                reading["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                print(json.dumps(reading), flush=True)
                time.sleep(args.interval)

            if args.api_url:
                try:
                    prediction = send_prediction(readings, args.api_url)
                except (URLError, TimeoutError, json.JSONDecodeError) as exc:
                    parser.exit(1, f"Prediction request failed: {exc}\n")
                print("Prediction:", json.dumps(prediction), flush=True)

            item_number += 1
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
