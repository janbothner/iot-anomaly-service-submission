"""Tests for sending simulated sensor readings to the REST API."""

import io
import json
import unittest
from unittest.mock import patch

from simulate_stream import main, send_prediction


class StreamApiTests(unittest.TestCase):
    @patch("simulate_stream.urlopen")
    def test_sends_readings_in_json_post_request(self, mock_urlopen):
        readings = [{"item_id": "ITEM-00001", "temperature_c": 45.0}]
        response = {"item_id": "ITEM-00001", "anomaly_score": -0.1, "is_anomaly": False}
        mock_urlopen.return_value = io.BytesIO(json.dumps(response).encode("utf-8"))

        result = send_prediction(readings, "http://127.0.0.1:5000/predict")

        self.assertEqual(result, response)
        request = mock_urlopen.call_args.args[0]
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(json.loads(request.data), {"readings": readings})
        self.assertEqual(mock_urlopen.call_args.kwargs["timeout"], 5)

    def test_sends_one_request_per_completed_item(self):
        arguments = [
            "simulate_stream.py", "--items", "2", "--interval", "0",
            "--api-url", "http://127.0.0.1:5000/predict",
        ]
        response = {"item_id": "ITEM-00001", "anomaly_score": -0.1, "is_anomaly": False}

        with patch("sys.argv", arguments), \
             patch("simulate_stream.time.sleep"), \
             patch("simulate_stream.send_prediction", return_value=response) as mock_send, \
             patch("builtins.print"):
            main()

        self.assertEqual(mock_send.call_count, 2)
        for call in mock_send.call_args_list:
            self.assertEqual(len(call.args[0]), 5)
            self.assertEqual(call.args[1], "http://127.0.0.1:5000/predict")


if __name__ == "__main__":
    unittest.main()
