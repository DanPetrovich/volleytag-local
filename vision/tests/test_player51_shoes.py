import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import player51_shoes as shoes


def person(x=20, color=1., direct=0.):
    return dict(box=[x, 30, x+40, 130], shoe=color, direct_confidence=direct, source="generic")


class ShoeTrack(unittest.TestCase):
    def test_follow_hidden_feet_without_confirming_a_distant_teammate(self):
        teammate = person(180, 0., .87)
        target = [person(20+i*4, float(i in (0, 1, 5, 6))) for i in range(7)]
        path = shoes.track([i*.2 for i in range(7)], [[teammate, c] for c in target])
        self.assertEqual([q["track"] for q in path], target)
        self.assertGreaterEqual(path[3]["votes"], 2)
        self.assertIs(shoes.fuse(teammate, path[0]), target[0])
        self.assertEqual(list(shoes.phases([i*.2 for i in range(7)], path)),
                         ["acquired", "checked", "following", "following", "following",
                          "checked", "checked"])

    def test_no_invented_box_or_long_range_color_transfer(self):
        path = shoes.track([0., .2, .4, .6, 2., 2.2, 2.4, 2.6], [
            [person()], [person()], [], [person(240, 0.)], [person(color=0.)],
            [], [person(160)], [person(162)]])
        self.assertTrue(all(not q["track"] for q in path[2:6]))
        self.assertEqual(path[6]["votes"], 2)
        phases = list(shoes.phases([0., .2, .4, .6, 2., 2.2, 2.4, 2.6], path))
        self.assertEqual(phases[2:7], ["lost"]*4 + ["reacquired"])

    def test_ambiguity_and_single_flash_preserve_original(self):
        base = person(200, 0., .7)
        path = shoes.track([.1, .3], [[person(), person(160)], [person(), person(160)]])
        self.assertTrue(all(not q["track"] for q in path))
        cue, = shoes.track([0], [[person(), base]])
        self.assertEqual(cue["votes"], 1)
        self.assertIs(shoes.fuse(base, cue), base)
        self.assertIsNone(shoes.fuse(None, cue))

    def test_invalid_times(self):
        for times in ([1., 1.], [2., 1.], [1., float("nan")], [0.]):
            with self.assertRaises(ValueError):
                shoes.track(times, [[], []])

    def test_scan_distinguishes_fallback_and_track_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, cv2=unittest.mock.Mock()):
            video, output = Path(folder)/"test.mp4", Path(folder)/"out.csv"
            video.touch()
            cv = sys.modules["cv2"]
            cv.VideoCapture.return_value.read.return_value = (True, object())
            fallback = dict(person(120, 0., .55), source="direct")
            data = dict(schema="volleytag.dense-fused-candidates.v1", video=str(video),
                        times=[0., .2, 2., 3.], candidate_sets=[
                            [person()], [person(21)], [fallback], []])
            with patch.object(shoes, "observe", side_effect=lambda frame, c, side: c):
                shoes.scan(video, data, "far", output)
            with output.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r["source"] for r in rows], ["shoes", "shoes", "direct", ""])
            self.assertEqual(rows[2]["phase"], "lost")
            self.assertEqual(rows[2]["track_x1"], "")
            self.assertEqual(rows[2]["direct_x1"], "120")
            self.assertEqual([r["review_alternative"] for r in rows], ["1", "1", "0", "0"])
            self.assertEqual(rows[3]["state"], "missing")
            cv.VideoCapture.return_value.release.assert_called_once()
            with self.assertRaises(FileExistsError):
                shoes.scan(video, data, "far", output)

    def test_short_interruption_resets_status_without_interpolating_the_gap(self):
        times = [0., .2, .4, .6, .8]
        results = shoes.track(times, [[person()], [person()], [], [person()], [person()]])
        self.assertEqual(list(shoes.phases(times, results)),
                         ["acquired", "checked", "lost", "reacquired", "checked"])

    def test_black_white_green_and_orange_floor(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("local image test requires numpy")
        for color in [(18, 18, 18), (235, 235, 235), (35, 202, 86), (90, 127, 220)]:
            frame = np.full((300, 240, 3), [90, 127, 220], dtype="uint8")
            frame[30:120, 20:60] = 33
            frame[120:130, 23:54] = color
            self.assertEqual(shoes.observe(frame, person(), "far")["shoe"], 0.)
        frame[:] = (120, 170, 192)
        frame[30:120, 20:60] = 33
        frame[120:130, 23:54] = (96, 135, 223)
        self.assertGreater(shoes.observe(frame, person(), "far")["shoe"], .4)
        self.assertIsNone(shoes.observe(frame, person(), "near"))
