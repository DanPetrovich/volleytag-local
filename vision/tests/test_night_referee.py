"""Synthetic tests for the optional referee audit. No models or media dependencies."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import night_referee as audit
from referee_followup import followup
from referee_pose import crop, Observations
from referee_score import changes, observe
from referee_signal import active_end, contextual, gestures


def frame(t, signal):
    pose = [[0, 0, 0] for _ in range(13)]
    for j in (5, 6):
        x = 102 if j == 5 else 122
        pose[j] = [x, 85, .95]
        pose[j+2] = [x, 102, .96]
        pose[j+4] = [x, 114, .91]
        pose[j+6] = [x, 122, .96]
    if signal:
        pose[7] = [80, 87, .95]
        pose[9] = [60, 85, .95]
    return dict(t=t, people=[dict(score=.85, joints=pose)])


def event(t):
    return dict(t=t, lo=t-.2, hi=t+.2, frames=3)


def row(i=1, start=10., end=15., game=1, before=(1, 0)):
    score = dict(before=list(before), after=[before[0]+1, before[1]], events=[])
    return dict(id=f"r{i}", set=game, start=start, end=end, a=score, b=deepcopy(score))


class Signals(unittest.TestCase):
    def test_hands_group_and_reset(self):
        frames = [frame(t*.2, t in (1, 2, 4, 13, 14)) for t in range(1, 17)]
        self.assertEqual([s["frames"] for s in gestures(frames)], [3, 2])
        self.assertEqual([s["frames"] for s in gestures(frames, [(0, 1)])], [2])
        self.assertFalse(gestures([frame(2, False), dict(t=3, people=[])]))

    def test_incomplete_arm_and_person_outside_chair(self):
        f = frame(2, True)
        f["people"][0]["joints"][9][2] = .01
        self.assertFalse(gestures([f]))
        f = frame(3, True)
        for joint in f["people"][0]["joints"]:
            joint[0] += 91
        self.assertFalse(gestures([f]))

    def test_end_without_end_annotation(self):
        signals = [event(6), event(10.3), event(16.5), event(22)]
        self.assertEqual(active_end(signals, 10)["estimate"], 15)
        self.assertIsNone(active_end(signals, 10, 16))
        self.assertIsNone(active_end([event(50)], 10))
        self.assertIsNone(active_end([], 10))

    def test_no_phase_flip_after_missing_signal(self):
        rows = [row(), row(2, 25, 30)]
        typed = contextual([event(t) for t in (6, 21, 31)], rows)
        self.assertEqual([set(r) for r in typed], [{"serve"}, {"serve", "end"}])
        self.assertEqual(typed[1]["serve"]["t"], 21)

    def test_no_shared_gesture_across_short_pause(self):
        rows = [row(), row(2, 20, 24)]
        self.assertEqual(sum(map(len, contextual([event(16)], rows))), 1)
        hints = contextual([event(15.8), event(16.7)], rows)
        if hints[0] and hints[1]:
            self.assertLess(hints[0]["end"]["t"], hints[1]["serve"]["t"])


class Score(unittest.TestCase):
    def test_return_after_a_pause_is_separate_from_local_change(self):
        events = [event(16)]
        result = audit.assess(row(), events, {"end": events[0]}, [], "top")
        digits = [dict(t=11+i*.2, rows=["0", "0"]) for i in range(3)]
        digits += [dict(t=20+i*.2, rows=["f"*16, "0"]) for i in range(3)]
        delayed = followup(digits, result, 22, "top", [])
        self.assertEqual(delayed["row"], "top")
        self.assertTrue(delayed["agrees"])
        self.assertIsNone(result["winner"])
        self.assertFalse(followup(digits, result, 22, "bottom", [])["agrees"])
        self.assertIsNone(followup(digits, result, 20, "top", []))
        self.assertIsNone(followup(digits, result, 22, "top", [(20, 21)]))
        self.assertIsNone(followup(digits, dict(result, gestures={}), 22, "top", []))
        self.assertIsNone(followup(digits, dict(result, changes=events), 22, "top", []))

    def test_stale_graphic_does_not_confirm_a_new_point(self):
        events = [event(16)]
        result = audit.assess(row(), events, {"end": events[0]}, [], "top")
        digits = [dict(t=11+i*.2, rows=["f"*16, "0"]) for i in range(55)]
        self.assertIsNone(followup(digits, result, 22, "top", []))

    def test_changed_digits_need_stable_neighbors_and_one_row(self):
        def readout(a, b):
            return [dict(t=i*.2, rows=["0", "0"] if i < 5 else [a, b]) for i in range(10)]
        bright = "f"*16
        self.assertEqual(changes(readout("0", bright))[0]["row"], "bottom")
        self.assertEqual(changes(readout(bright, "0"))[0]["row"], "top")
        self.assertFalse(changes(readout(bright, bright)))
        self.assertFalse(changes(readout("0", "0")))
        data = readout("0", bright)
        data[4]["rows"] = None
        self.assertFalse(changes(data))
        data = readout("0", bright)
        for r in data[5:]:
            r["t"] += 4
        self.assertFalse(changes(data))

    def test_no_personal_credit_even_with_exact_agreement(self):
        r = row()
        copy = deepcopy(r)
        signals = [event(16)]
        result = audit.assess(r, signals, {"end": signals[0]}, [dict(t=17, row="top")], "top")
        self.assertEqual(result["winner"], "team")
        self.assertNotIn("scorer", result)
        self.assertNotIn("result", result)
        self.assertEqual(copy, r)

    def test_no_change_or_ambiguous_point(self):
        r = row()
        update = dict(t=17, row="bottom")
        for updates, side, expected in (([], "top", "unknown"), ([update], None, "unknown"),
                                        ([update], "top", "conflict"),
                                        ([update, update], "bottom", "multiple_changes")):
            result = audit.assess(r, [event(16)], {}, updates, side)
            self.assertIsNone(result["winner"])
            self.assertEqual(result["status"], expected)
        self.assertIsNone(audit.assess(r, [], {}, [update], "bottom", 16)["winner"])
        r["a"]["after"] = [1, 1]
        self.assertIsNone(audit.agreement(r))
        r["b"] = None
        self.assertIsNone(audit.agreement(r))


class Review(unittest.TestCase):
    def test_opening_is_never_an_automatic_insertion(self):
        rows = [row(before=(0, 0)), row(2, 20, 24), row(3, 100, 105, 2)]
        original = deepcopy(rows)
        gap, = audit.openings(rows)
        self.assertEqual((gap["start"], gap["end"]), (55, 100))
        review = audit.opening_review(gap, [event(71), event(96)], [], [(61, 69)])
        self.assertEqual([x["start"] for x in review["candidates"]], [69])
        self.assertEqual(review["after_return"], 0)
        self.assertTrue(review["review"])
        self.assertNotIn("winner", review)
        empty = audit.opening_review(gap, [], [], [])
        self.assertTrue(empty["review"])
        self.assertEqual((empty["start"], empty["end"]), (55, 100))
        self.assertEqual(rows, original)

    def test_only_the_first_motion_after_a_bumper_is_highlighted(self):
        gap = dict(id="r40", start=30, end=71, set=2, review=True)
        signals = [event(t) for t in (35, 44, 49, 51, 65)]
        review = audit.opening_review(gap, signals, [], [(45, 47)])
        self.assertEqual(review["after_return"], 2)
        self.assertEqual(len(review["candidates"]), 4)
        self.assertIsNone(audit.opening_review(gap, signals, [], [])["after_return"])

    def test_first_set_is_clipped_and_scans_are_disjoint(self):
        rows = [row(), row(2, 18, 30), row(3, 40, 100)]
        gaps = list(audit.openings(rows))
        self.assertEqual(gaps[0]["start"], 0)
        spans = list(audit.spans(rows, {"r1", "r2", "r3"}, gaps))
        self.assertTrue(all(b-a <= 66 for a, b in spans))
        self.assertEqual(spans[0][1], spans[1][0])

    def test_crop_and_cached_only(self):
        for box in ([.1, 0, .1, .2], [0, 0, .8, .2], [0, 0, .1, float("nan")]):
            with self.assertRaises(ValueError):
                crop(box)
        box = [.95, .8, 1, 1]
        x, y, size = crop(box)
        self.assertLessEqual(x+size, 1280)
        self.assertLessEqual(y+size, 720)
        with tempfile.TemporaryDirectory() as d, patch("referee_pose.digest", return_value="v"):
            cache = Observations(Path(d), cached_only=True)
            with self.assertRaisesRegex(ValueError, "missing referee"):
                cache.scan(None, "lock", box, 0, 5)
            with self.assertRaisesRegex(ValueError, "missing scoreboard"):
                observe(None, "lock", 0, 5, Path(d), only=True)
            with patch("referee_score.sample", return_value=[dict(t=1, rows=None)]):
                observe(None, "lock", 0, 5, Path(d))
            path, = Path(d).glob("digits-*.json")
            path.write_text('{"lock":"bad","rows":[]}')
            with self.assertRaisesRegex(ValueError, "changed scoreboard"):
                observe(None, "lock", 0, 5, Path(d), only=True)


if __name__ == "__main__":
    unittest.main()
