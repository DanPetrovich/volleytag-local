import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from player51_path import export, localize, preserve


def player(x=0, score=.9):
    return {"box": [x, 0, x+50, 100], "direct_confidence": score}


class PlayerPath(unittest.TestCase):
    def test_preserve_corrects_only_ambiguous_frames(self):
        middle = player(10, .62)
        times = [0, .24, .48]
        rows = [[player()], [player(400, .75), middle], [player(20)]]
        self.assertIs(preserve(times, rows)[1], middle)
        rows[1][0] = player(400, .86)
        self.assertIs(preserve(times, rows)[1], rows[1][0])
        rows[1] = [player(400, .06)]
        self.assertIs(preserve(times, rows)[1], rows[1][0])
        rows[1] = []
        self.assertEqual(preserve(times, rows)[1], player(10, 0))
        rows[0] = [player(0, .5)]
        self.assertIsNone(preserve(times, rows)[1])

    def test_motion_outweighs_single_wrong_player(self):
        middle = player(10, .62)
        path = localize([0, .4, .8], [[player()], [player(400), middle], [player(20)]])
        self.assertIs(path[1][0], middle)
        self.assertEqual([mark for _, mark in path], [True, False, True])

    def test_generic_and_isolated_boxes_cannot_trigger_marker(self):
        generic = dict(player(0, 0), confidence=.99, track_id=51)
        self.assertEqual(localize([0], [[generic]]), [(None, False)])
        self.assertFalse(localize([0], [[player()]])[0][1])
        ambiguous = [[player(), player(400, .75)], [player()]]
        self.assertFalse(localize([0, .25], ambiguous)[0][1])

    def test_short_gap_is_an_estimate_only(self):
        path = localize([0, .4, .8], [[player()], [], [player(10)]])
        self.assertEqual(path[1], (player(5, 0), False))
        self.assertFalse(any(mark for _, mark in path))
        for times in ([0, .4, 1.1], [0, .4, .8]):
            last = 0 if times[-1] > 1 else 500
            result = localize(times, [[player()], [], [player(last)]])
            self.assertEqual(result[1], (None, False))

    def test_no_interpolation_chain_or_cross_break_support(self):
        path = localize([0, .4, .8, 1.2, 1.6], [[player()], [], [], [], [player()]])
        self.assertEqual(path[1:4], [(None, False)]*3)
        self.assertEqual([m for _, m in localize([0, 3], [[player()], [player()]])],
                         [False, False])

    def test_malformed_cache(self):
        for times in ([], [0], [1, 1], [2, 1], [0, float("nan")]):
            with self.assertRaises(ValueError):
                localize(times, [[], []])
        for bad in (player(score=1.1), player(float("inf")), dict(player(), box=[0]*4)):
            with self.assertRaises(ValueError):
                localize([0], [[bad]])

    def test_export_is_separate_and_exclusive(self):
        payload = dict(schema="volleytag.dense-fused-candidates.v1", times=[0, .4, .8],
                       candidate_sets=[[player()], [player()], []])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"route.csv"
            export(payload, path)
            with path.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r["marker51"] for r in rows], ["1", "1", "0"])
            self.assertEqual(rows[-1]["state"], "missing")
            with self.assertRaises(FileExistsError):
                export(payload, path)
