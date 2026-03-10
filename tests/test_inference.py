import unittest
import time

import numpy as np

from src.utils import calculate_fps, predict_crowd_trend, resize_frame


class TestInferenceUtils(unittest.TestCase):
    def test_resize_frame(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        resized = resize_frame(frame, width=960, height=540)
        self.assertEqual(resized.shape, (540, 960, 3))

    def test_calculate_fps(self):
        prev_time = time.time() - 0.1
        fps, current = calculate_fps(prev_time)
        self.assertTrue(9.0 < fps < 11.5)
        self.assertGreater(current, prev_time)

    def test_calculate_fps_none(self):
        fps, current = calculate_fps(None)
        self.assertEqual(fps, 0.0)
        self.assertIsInstance(current, float)

    def test_predict_crowd_trend_rising(self):
        prediction = predict_crowd_trend([2, 4, 6, 8, 10])
        self.assertEqual(prediction["trend_direction"], "RISING")
        self.assertGreaterEqual(prediction["predicted_count"], 10)
        self.assertIn(prediction["predicted_density"], {"LOW", "MEDIUM", "HIGH"})


if __name__ == "__main__":
    unittest.main()
