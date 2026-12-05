"""Tests for item-level feature extraction."""

import unittest

from features import extract_features


class ExtractFeaturesTests(unittest.TestCase):
    def test_calculates_mean_per_sensor(self):
        readings = [
            {"item_id": "ITEM-00001", "temperature_c": 40 + i,
             "humidity_pct": 50 + 2 * i, "sound_db": 70}
            for i in range(5)
        ]
        self.assertEqual(extract_features(readings), [42, 54, 70])

    def test_rejects_incomplete_item(self):
        readings = [{"item_id": "ITEM-00001"}]
        with self.assertRaisesRegex(ValueError, "Expected 5 readings"):
            extract_features(readings)

    def test_rejects_mixed_items(self):
        readings = [
            {"item_id": "ITEM-00001" if i < 4 else "ITEM-00002"}
            for i in range(5)
        ]
        with self.assertRaisesRegex(ValueError, "same item"):
            extract_features(readings)


if __name__ == "__main__":
    unittest.main()
