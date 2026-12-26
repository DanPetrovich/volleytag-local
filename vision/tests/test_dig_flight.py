"""Synthetic checks of recovery. No video decoder, model, or user data required."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dig_continuation as continuation
from dig_elevation import raised
from dig_flight import locate
import dig_motion
import night_swing
import swing_frames
from swing_chain import analyze
from test_swing_chain import BASE, NET, action, detail, path


def scene(gap=3, incoming=-16):
    frames = [dict(z, people=[]) for z in path()]
    for frame in frames:
        age = round((frame["t"]-10)*25)
        if abs(age) < gap:
            frame["balls"] = []
        elif age < 0:
            frame["balls"][0][0] = 500+incoming*age
    return frames


def samples(frames):
    return [(f["t"], f["balls"]) for f in frames]


class Flight(unittest.TestCase):
    def test_occlusion_and_two_linked_flights(self):
        for gap in (3, 4):
            frames = scene(gap)
            old = analyze(frames, 10, "near", NET, detail)
            before = deepcopy(old)
            self.assertIsNone(old["first"])
            result = continuation.recover(frames, [[]]*len(frames), 10, "near", NET, detail, old)
            self.assertEqual(old, before)
            self.assertEqual(result["status"], "flight")
            self.assertAlmostEqual(result["point"]["time_s"], 10, delta=.04)
            self.assertAlmostEqual(result["point"]["x"], 500, delta=8)
            self.assertEqual(result["point"]["gap"], 2*gap)
            self.assertEqual(len(result["sequence"]["flights"]), 2)
            self.assertAlmostEqual(result["sequence"]["third"]["time_s"], 12, delta=.06)

    def test_floor_long_gap_and_one_way_flight_abstain(self):
        for frames, reason in [(scene(3, 6), "possible_floor"), (scene(6), "insufficient"),
                               (scene()[:20], "insufficient"), ([], "insufficient")]:
            old = analyze(frames, 10, "near", NET, detail)
            r = continuation.recover(frames, [[]]*len(frames), 10, "near", NET,
                                     lambda p: action(p["x"], p["time_s"], moving=False), old)
            self.assertEqual(r["status"], reason)
            self.assertIsNone(r["sequence"])
            self.assertIsNone(r["opponent"])

    def test_raise_requires_moving_arm_above_feet_on_correct_side(self):
        point = dict(x=500, y=240, size=16, time_s=10)
        poses = action()
        self.assertTrue(raised(poses, point, "near", NET))
        self.assertIsNone(raised(poses, point, "far", NET))
        self.assertIsNone(raised(action(moving=False), point, "near", NET))
        self.assertIsNone(raised(poses[:12], point, "near", NET))
        for frame in poses:
            for joint in frame["people"][0]["joints"]:
                joint[1] += 178
        self.assertIsNone(raised(poses, dict(point, y=418), "near", NET))

    def test_bounce_like_turn_can_have_positive_arm_evidence(self):
        frames = scene(3, 6)
        old = analyze(frames, 10, "near", NET, detail)
        result = continuation.recover(frames, [[]]*len(frames), 10, "near", NET, detail, old)
        self.assertEqual(result["status"], "elevated")
        self.assertGreaterEqual(result["arm"]["frames"], 2)
        self.assertTrue(result["sequence"])

    def test_colour_cannot_invent_a_turn_or_competing_balls(self):
        data = samples(scene())
        only = [(t, []) for t, _ in data]
        colours = [b for _, b in data]
        self.assertEqual(locate(only, colours, 10), (None, "insufficient"))
        self.assertEqual(list(continuation.enriched(only, colours)), only)
        pair = [(t, b+[[x+200, y, q, d] for x, y, q, d in b]) for t, b in data]
        self.assertEqual(locate(pair, [[]]*len(pair), 10), (None, "competing"))
        with self.assertRaises(ValueError):
            locate(data, colours[1:], 10)

    def test_colour_bridges_missing_frames_with_neural_support(self):
        data = samples(scene())
        sparse = [(t, b if i % 2 else []) for i, (t, b) in enumerate(data)]
        point, status = locate(sparse, [b for _, b in data], 10)
        self.assertEqual(status, "flight")
        self.assertGreaterEqual(min(point["detector"]), 1)

    def test_wrong_team_unsupported_or_multiple_routes_do_not_count(self):
        frames = scene()
        old = analyze(frames, 10, "near", NET, detail)
        for side, close in [("far", detail), ("near", lambda p: [] if p["time_s"] > 11.6 else detail(p))]:
            r = continuation.recover(frames, [[]]*len(frames), 10, side, NET, close, old)
            self.assertIsNone(r["sequence"])
        prior = analyze(path(), 10, "near", NET, detail)
        orig = deepcopy(prior)
        r = continuation.recover([], [], 10, "near", NET, lambda p: self.fail(), prior)
        self.assertEqual(prior, orig)
        self.assertIsNone(r["sequence"])
        prior.update(sequence=None, possible_sequences=prior["possible_sequences"]*2)
        r = continuation.recover([], [], 10, "near", NET, detail, prior)
        self.assertIsNone(r["sequence"])
        self.assertEqual(r["alternatives"], 2)

    def test_one_distant_receiver_needs_repeated_arm_evidence(self):
        point = dict(time_s=10, x=500, y=120)
        poses = action(far=True)
        for frame in poses:
            player, = frame["people"]
            player["box"][3] = player["box"][1]+74
        result = continuation.body([], poses, point, "far", NET, "receiver")
        self.assertTrue(result["weak"])
        self.assertEqual(result["reason"], "repeated_arm")
        for frame in poses:
            if frame["t"] != 10:
                for joint in frame["people"][0]["joints"]:
                    joint[2] = .01
        self.assertIsNone(continuation.body([], poses, point, "far", NET, "receiver"))


class Integration(unittest.TestCase):
    def test_sheet_marks_include_turn_and_no_duplicate_continuation(self):
        primary = analyze(path(), 10, "near", NET, detail)
        first = primary.pop("first")
        primary["first"] = None
        rec = dict(point=first, status="flight", sequence=primary["sequence"], opponent=None)
        marks = night_swing.sheet_marks(primary, [], rec)
        self.assertEqual([k for k, _ in marks], ["1?", "2", "3"])
        primary["possible_sequences"] = []
        self.assertEqual([k for k, _ in night_swing.sheet_marks(primary, [], rec)], ["1?", "2?", "3?"])
        rec.update(status="possible_floor", sequence=None)
        self.assertEqual(night_swing.sheet_marks(primary, [], rec), [("floor?", first)])

    def test_new_path_cannot_change_existing_grade(self):
        frames = scene()
        item = dict(BASE, set=1, rally="r1", time_s=10)
        profile = dict(sides={"1": "near"}, net=[0, 180, 640, 180], orange=True)
        with patch("night_swing.colour_scan", return_value=[[]]*len(frames)) as scan, \
                patch("night_swing.Detector") as detector, patch("night_swing.Detail") as zoom:
            detector.scan.return_value = frames
            zoom.scan.side_effect = lambda v, lock, x, p: detail(p)
            args = (None, "lock", item, profile, detector, zoom)
            original = night_swing.review(*args)
            scan.assert_not_called()
            repaired = night_swing.review(*args, repair=True)
            self.assertTrue(repaired.pop("recovery")["sequence"])
            self.assertEqual(original, repaired)
            self.assertEqual(repaired["proposal"]["result"], "in_play")

    def test_cache_integrity_and_exact_clock(self):
        item = dict(time_s=10, start=9, end=11)
        frames = [dict(t=9.02)]
        with tempfile.TemporaryDirectory() as root, patch.object(swing_frames, "digest", return_value="v"):
            detector = swing_frames.Detector(Path(root), cached_only=True)
            def scan():
                return dig_motion.scan(detector, None, "video", item, frames)

            with self.assertRaisesRegex(ValueError, "missing colour"):
                scan()
            detector.cached_only = False
            with patch.object(dig_motion, "decode", return_value=[[]]):
                self.assertEqual(scan(), [[]])
            detector.cached_only = True
            self.assertEqual(scan(), [[]])
            frames[0]["t"] += .04
            with self.assertRaisesRegex(ValueError, "clocks"):
                scan()
            file, = Path(root).glob("*.json")
            file.write_text('{"motion":[],"lock":"broken"}')
            with self.assertRaisesRegex(ValueError, "changed colour"):
                scan()
