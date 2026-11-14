import unittest

from vision.diagnose_stes_transfer_scores import match_events, select_peaks


class DiagnoseStesTransferScoresTest(unittest.TestCase):
    def test_peak_selection_applies_threshold_and_nms(self):
        rows = [[0.0, 0.0, 0.0] for _ in range(60)]
        rows[10][1] = 0.8
        rows[20][1] = 0.7
        rows[50][1] = 0.6
        self.assertEqual(
            [row["frame"] for row in select_peaks(rows, 1, 0.5, nms_frames=25)],
            [10, 50],
        )

    def test_matching_is_one_to_one(self):
        predictions = [
            {"frame": 12, "score": 0.7},
            {"frame": 31, "score": 0.8},
            {"frame": 90, "score": 0.9},
        ]
        self.assertEqual(match_events([10, 30], predictions, 3), (2, 1, 0))


if __name__ == "__main__":
    unittest.main()
