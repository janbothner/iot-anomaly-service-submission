"""Prepare sensor readings for anomaly detection."""

from statistics import mean

from simulate_stream import READINGS_PER_ITEM

SENSOR_FIELDS = ("temperature_c", "humidity_pct", "sound_db")


def extract_features(readings):
    """Return the mean sensor values for one completed item."""
    if len(readings) != READINGS_PER_ITEM:
        raise ValueError(f"Expected {READINGS_PER_ITEM} readings per item.")

    item_id = readings[0]["item_id"]
    if any(reading["item_id"] != item_id for reading in readings):
        raise ValueError("All readings must belong to the same item.")

    return [mean(reading[field] for reading in readings) for field in SENSOR_FIELDS]
