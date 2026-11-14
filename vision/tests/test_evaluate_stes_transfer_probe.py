import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = (
    Path(__file__).parents[1] / "server" / "evaluate_stes_transfer_probe.py"
)
SPEC = importlib.util.spec_from_file_location("evaluate_stes_transfer_probe", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class TransferProbeMetricsTest(unittest.TestCase):
    def test_select_peaks_applies_threshold_and_nms(self):
        scores = [[0.0, 0.0, value] for value in (0.1, 0.8, 0.7, 0.1, 0.6)]
        self.assertEqual(
            MODULE.select_peaks(scores, 2, threshold=0.25, window=1),
            [{"frame": 1, "score": 0.8}, {"frame": 4, "score": 0.6}],
        )

    def test_match_events_is_one_to_one(self):
        predictions = [
            {"frame": 9, "score": 0.7},
            {"frame": 12, "score": 0.9},
            {"frame": 40, "score": 0.8},
        ]
        self.assertEqual(MODULE.match_events([10, 42], predictions, 3), (2, 1, 0))


if __name__ == "__main__":
    unittest.main()
