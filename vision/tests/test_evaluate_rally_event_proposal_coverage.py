import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate_rally_event_proposal_coverage import covered_duration, deduplicate, match


class RallyEventProposalCoverageTest(unittest.TestCase):
    def test_match_is_one_to_one(self):
        proposals = [{"signal": "whistle", "anchor_s": 10.0,
                      "start_s": 9.0, "end_s": 19.0}]
        self.assertEqual(1, len(match([11.0, 12.0], proposals)))

    def test_covered_duration_merges_overlaps(self):
        rows = [{"start_s": 1.0, "end_s": 4.0},
                {"start_s": 3.0, "end_s": 7.0},
                {"start_s": 9.0, "end_s": 10.0}]
        self.assertEqual(7.0, covered_duration(rows))

    def test_deduplicate_only_merges_same_signal(self):
        rows = [
            {"signal": "motion", "anchor_s": 1.0, "start_s": 0.0, "end_s": 3.0},
            {"signal": "motion", "anchor_s": 1.5, "start_s": 0.0, "end_s": 4.0},
            {"signal": "referee", "anchor_s": 1.6, "start_s": 0.0, "end_s": 4.0},
        ]
        result = deduplicate(rows)
        self.assertEqual(2, len(result))
        self.assertEqual({"motion", "referee"}, {row["signal"] for row in result})


if __name__ == "__main__":
    unittest.main()
