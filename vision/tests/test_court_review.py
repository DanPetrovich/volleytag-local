"""A court check can add review evidence, never rewrite a frozen read."""

from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import court_review
import court_view
import night_referee
import wall_calibration
from court_play import airborne, estimate, flights
from wall_score import changed_field, evidence, patches, plateaus, step


def window(t, score, masks=None):
    return dict(lo=t, hi=t+.4, score=score, masks=masks)


def cue(t):
    return dict(t=t, lo=t-.3, hi=t+.3, frames=4)


class CourtMotion(unittest.TestCase):
    def test_motion_needs_three_consecutive_frames_in_live_play(self):
        frames = [dict(t=i*.1, balls=[[100+i*9, 88+i*i, .9]]) for i in range(5)]
        self.assertEqual(len(flights(airborne(frames, []), 0, 1)), 1)
        self.assertFalse(airborne(frames, [(.18, .24)]))
        self.assertFalse(airborne(frames[:2]+frames[3:], []))
        for row in frames:
            row["balls"][0][1] = 210
        self.assertFalse(airborne(frames, []))

    def test_no_result_from_a_still_ball_or_a_score_alone(self):
        self.assertFalse(airborne([dict(t=i*.1, balls=[[50, 50, 1]]) for i in range(5)], []))
        self.assertIsNone(estimate(10, 15, [], [dict(t=12)], [])["estimate"])

    def test_delayed_signal_and_replay_are_not_cut_points(self):
        times = [10.5, 10.6, 10.7, 10.8, 10.9, 18.1, 18.2, 18.3]
        raw = estimate(10, 17, [cue(16)], [dict(t=12)], times)
        self.assertEqual(raw["basis"], "flight_graphic")
        self.assertLess(raw["estimate"], 12.1)
        self.assertEqual(len(raw["flights"]), 1)
        self.assertNotIn("end", raw)
        self.assertNotIn("winner", raw)

    def test_court_cache_only_and_integrity(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            with self.assertRaisesRegex(ValueError, "missing court"):
                court_view.observe(None, "s", 0, 3, None, folder, True)
            with patch("court_view.extract", return_value=[]):
                court_view.observe(None, "s", 0, 3, None, folder)
            self.assertEqual(court_view.observe(None, "s", 0, 3, None, folder, True), [])
            cache, = folder.iterdir()
            cache.write_text('{"lock":"bad","rows":[]}')
            with self.assertRaisesRegex(ValueError, "changed court"):
                court_view.observe(None, "s", 0, 3, None, folder, True)


class Panel(unittest.TestCase):
    def test_manual_layout_and_per_set_assignment(self):
        self.assertEqual(court_review.side_map(["1=right", "2=left"]), {1:"right", 2:"left"})
        for value in (["1=left", "1=right"], ["0=left"], ["2=team"]):
            with self.assertRaises(ValueError):
                court_review.side_map(value)
        self.assertFalse(court_view.regions(None))
        for box in ([], [0, 0, 22, 21, 21, 1, 40, 20], [0, 0, 22, 21, 44, -2, 50, 20]):
            with self.assertRaises(ValueError):
                court_view.regions(box)

    def test_one_glimpse_or_hidden_digits_do_not_form_a_state(self):
        data = [window(4, [1, 0]), window(4.5, [None, 0]), window(5, [1, 0])]
        self.assertFalse(plateaus(data))
        self.assertEqual(evidence([], 4, 6)["status"], "unreadable")

    def test_corrected_reset_simultaneous_and_multiple_updates(self):
        for later in ([2, 2], [1, 0], [1, 3], [0, 0]):
            self.assertIsNone(step([1, 1], later))
        rows = [window(1, [0, 0]), window(1.5, [0, 0]), window(2, [0, 1]),
                window(2.5, [0, 1]), window(3, [0, 2]), window(3.5, [0, 2])]
        runs = plateaus(rows)
        self.assertEqual(evidence(runs, 1, 4, "left")["status"], "ambiguous")
        self.assertEqual(evidence(runs, 1, 3, "left")["side"], "opponent")
        self.assertIsNone(evidence(runs, 1, 3)["side"])
        self.assertEqual(evidence(runs, 2, 3, "left")["status"], "one_score")

    def test_patch_cross_check_does_not_read_through_both_changes(self):
        data = [window(i/2, None, [7, 15] if i < 3 else [7, 240]) for i in range(6)]
        self.assertEqual(changed_field(patches(data), 0, 3)["field"], "right")
        for a in data[3:]:
            a["masks"][0] = 240
        self.assertIsNone(changed_field(patches(data), 0, 3))

    def test_conflict_remains_visible(self):
        report = dict(graphic=None, readings="team", delayed=None, status="unknown")
        wall = dict(status="increment", side="opponent")
        self.assertEqual(court_review.agreement(report, wall), "conflict")
        report["delayed"] = dict(agrees=False)
        self.assertEqual(court_review.agreement(report, wall), "review")

    def test_score_without_flight_does_not_make_a_play(self):
        gap = dict(after_return=None, candidates=[dict(signal=cue(6), start=0, end=8)],
                   changes=[dict(t=7)])
        result = court_review.opening(gap, [], dict(status="one_score"))
        self.assertFalse(result["inspect_first"])
        self.assertEqual(len(result["candidates"]), 1)

    def test_compare_after_bumper_separately_and_preserve_full_interval(self):
        gap = dict(after_return=1, candidates=[dict(signal=cue(3), start=0, end=5),
                   dict(signal=cue(10), start=7, end=13)], changes=[])
        wall = dict(status="ambiguous")
        local = dict(status="increment", states=[dict(hi=9), dict(lo=10)])
        copy = deepcopy(gap)
        result = court_review.opening(gap, [1, 1.1, 1.2, 8, 8.1, 8.2], wall, local)
        self.assertEqual(gap, copy)
        self.assertEqual(result["inspect_first"], [1])
        self.assertEqual(result["wall"], wall)
        self.assertEqual(result["after_return"], local)
        self.assertNotIn("winner", result)

    def test_requires_matching_font_and_fields(self):
        with patch("night_referee.local"), patch("night_referee.snapshot",
                                                return_value=({"video":"test", "rows":[]}, "s")), \
                patch("night_referee.predict", return_value=[]):
            with self.assertRaisesRegex(ValueError, "wall-font"):
                night_referee.run(None, Path("missing-out"), None, [.1, .2, .2, .4], wall=[1]*8)

    @unittest.skipUnless(find_spec("numpy") and find_spec("cv2"), "optional vision stack")
    def test_private_calibration_roundtrip_and_reject_empty_frame(self):
        import cv2
        import numpy as np
        with tempfile.TemporaryDirectory() as name, patch("wall_calibration.local"):
            folder = Path(name)
            image = np.full((32, 36), 45, np.uint8)
            self.assertIsNone(wall_calibration.shape(image))
            target = folder/"panel.json"
            with self.assertRaisesRegex(ValueError, "all single-digit"):
                wall_calibration.calibrate(folder, target)
            for i in range(10):
                src = image.copy()
                cv2.putText(src, str(i), (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .88, 255, 2)
                cv2.imwrite(str(folder/f"{i}-a.png"), src)
            wall_calibration.calibrate(folder, target)
            atlas, _ = wall_calibration.load(target)
            self.assertEqual(wall_calibration.match(src, atlas), 9)
            target.write_text('{"samples":[],"lock":"bad"}')
            with self.assertRaisesRegex(ValueError, "changed"):
                wall_calibration.load(target)


if __name__ == "__main__":
    unittest.main()
