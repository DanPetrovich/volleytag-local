import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import cv2  # noqa: F401
    import numpy as np
    import ultralytics  # noqa: F401
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"optional review dependency unavailable: {error.name}")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import extract_review_features as review  # noqa: E402


class ReviewFeaturesTest(unittest.TestCase):
    def test_grid_respects_full_motion_context(self):
        np.testing.assert_array_equal(review.review_times(90, 390), np.arange(93, 389))
        np.testing.assert_array_equal(review.review_times(5.5, 10.5), [8.5])
        for bounds in [(-1, 15), (10, 14), (3, float("inf"))]:
            with self.assertRaises(ValueError):
                review.review_times(*bounds)

    def test_overlapping_windows_share_inference_and_keep_masked_rows(self):
        def frames(video, start_s, ticks):
            self.assertEqual(ticks, sorted(set(ticks)))
            for tick in ticks:
                yield tick, np.full((54, 96, 3), tick, dtype=np.uint8)

        calls = []

        def predict(images, **kwargs):
            self.assertEqual(kwargs, dict(imgsz=960, conf=.05, classes=[0], device="cpu",
                                          batch=len(images), verbose=False))
            calls.append([int(frame[0, 0, 0]) for frame in images])
            return [SimpleNamespace(boxes=None) for _ in images]

        with patch.object(review, "sampled_frames", frames), patch.object(
            review, "purple_runs",
            return_value=([{"start_s": 3, "end_s": 4, "bumper_kind": "replay_end"}], 7),
        ):
            payload = review.extract("match.mp4", 10, 17, SimpleNamespace(predict=predict),
                                     batch_size=4)
        self.assertEqual(calls, [[4, 5, 6, 7], [8, 9, 10, 11], [12]])
        np.testing.assert_array_equal(payload["times"], [13, 14, 15])
        np.testing.assert_array_equal(payload["replay_intervals"], [[13, 14]])
        self.assertEqual(payload["features"].shape, (3, 89))
        np.testing.assert_allclose(payload["features"][:, 0], 2 / 255, atol=1e-7)
        self.assertFalse(np.any(payload["features"][:, 38:]))

    def test_unpadded_pairs_are_absolute_and_include_single_bumpers(self):
        runs = [
            {"start_s": 1, "end_s": 3, "bumper_kind": "replay_start"},
            {"start_s": 7, "end_s": 8, "bumper_kind": "replay_end"},
            {"start_s": 11, "end_s": 12, "bumper_kind": "replay_start"},
        ]
        with patch.object(review, "purple_runs", return_value=(runs, 15)) as detector:
            mask = review.replay_intervals("match.mp4", 40, 55)
            detector.assert_called_once_with("match.mp4", start_s=40, end_s=55)
            np.testing.assert_array_equal(mask, [[41, 48], [51, 52]])
        with patch.object(review, "purple_runs", return_value=([], 15)):
            self.assertEqual(review.replay_intervals("match.mp4", 40, 55).shape, (0, 2))


if __name__ == "__main__":
    unittest.main()
