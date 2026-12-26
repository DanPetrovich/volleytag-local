"""Synthetic court on the source clock. No models, game data or GPU required."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import night_swing
import swing_chain as chain
import swing_frames
from paired_review import encode, read
from swing_detail import Detail


NET = (0, 360, 1280, 360)
BASE = dict(action="defense", result="in_play", pending=False, uncertain=False)


def action(x=500, t=10, far=False, moving=True):
    """Raise a hand before the hit and lower it relative to the shoulder afterwards."""
    frames = []
    top = 120 if far else 240
    for i in range(-9, 10):
        shift = abs(i)*2
        wrist = top+(0 if not moving or i < 1 else 68)
        joints = [[x, y+shift, .96] for y in (top+46, top+46, top+23, top+87, wrist, top+117)]
        box = [x-42, top+shift, x+42, top+200+shift]
        frames.append(dict(t=t+i/25, people=[dict(joints=joints, box=box)]))
    return frames


def path(second=True, third=True):
    frames = []
    for i in range(-20, 61):
        if i < 0:
            x, y = 500+6*i, 240+12*i
        elif i < 25:
            x, y = 500+8*i, 240-.75*i*(25-i)
        elif i < 50:
            x, y = 700-8*(i-25), 240-.75*(i-25)*(50-i)
        else:
            x, y = 500+17*(i-50), 240+9*(i-50)
        hide = (not second and 20 <= i < 31) or (not third and i >= 45)
        frames.append(dict(t=10+i/25, balls=[] if hide else [[x, y, .97, 16]]))
    return frames


def detail(p):
    return action(p["x"], p["time_s"])


class Motion(unittest.TestCase):
    def test_move_relative_to_shoulder_and_team_depth(self):
        hit = dict(x=500, y=240, time_s=10, vx=1.6, vy=.5, change=1.4)
        match = chain.actor(action(), hit, "near", NET, True)
        self.assertLessEqual(match["swing"]["start"], 0)
        self.assertGreater(match["swing"]["finish"], 0)
        self.assertIsNone(chain.actor(action(), hit, "far", NET, True))
        self.assertIsNone(chain.actor(action(moving=False), hit, "near", NET, True))
        self.assertIsNone(chain.actor(action(), dict(hit, change=.1), "near", NET, True))
        self.assertIsNone(chain.actor(action()[:10], hit, "near", NET, True))

    def test_downward_drive_and_occluded_hand(self):
        for hidden in [False, True]:
            samples = []
            for i in range(-12, 13):
                x = 440+i*(3 if i < 0 else -22)
                y = 124+i*(12 if i < 0 else 8)
                samples.append((i/25, [] if hidden and abs(i) < 2 else [[x, y, .95, 16]]))
            impact, = chain.turns(samples)
            self.assertAlmostEqual(impact["time_s"], 0, places=3)
            self.assertEqual(impact["x"], 440)
            self.assertGreater(impact["vy"], 0)
            self.assertFalse(chain.turns(samples[12:]))

    def test_three_connected_touches_and_a_third_without_swing(self):
        evidence = chain.analyze(path(), 10, "near", NET, detail)
        seq = evidence["sequence"]
        self.assertAlmostEqual(seq["second"]["time_s"], 11, delta=.06)
        self.assertAlmostEqual(seq["third"]["time_s"], 12, delta=.06)
        self.assertTrue(seq["attack"])
        self.assertEqual(len(seq["flights"]), 2)
        still = chain.analyze(path(), 10, "near", NET,
                              lambda p: action(p["x"], p["time_s"], moving=False))
        self.assertIsNone(still["sequence"]["attack"])
        self.assertEqual(chain.suggestion(BASE, still)["result"], "in_play")
        self.assertEqual(chain.suggestion(BASE, evidence)["result"], "positive")

    def test_missing_contact_ambiguous_path_and_wrong_side(self):
        for frames in (path(second=False), path(third=False), []):
            self.assertIsNone(chain.analyze(frames, 10, "near", NET, detail)["sequence"])
        self.assertIsNone(chain.analyze(path(), 10, "far", NET, detail)["sequence"])
        self.assertIsNone(chain.analyze(path(), 10, "near", NET,
                          lambda p: [] if p["time_s"] > 11.6 else detail(p))["sequence"])
        routes = chain.routes(path(), 10)
        routes["continuations"] *= 2
        with patch.object(chain, "routes", return_value=routes):
            self.assertIsNone(chain.analyze([], 10, "near", NET, detail)["sequence"])

    def test_receiver_and_opponent_are_checked_separately(self):
        hit = dict(time_s=9, x=460, y=120, vx=1.2, vy=.2, change=2)
        first = dict(time_s=10, x=500, y=240)
        routes = dict(first=first, incoming=[dict(hit=hit, fit={})], continuations=[])
        with patch.object(chain, "routes", return_value=routes):
            found = chain.analyze([], 10, "near", NET,
                                  lambda p: action(p["x"], p["time_s"], far=p is hit))
            self.assertEqual(found["opponent"]["hitter"]["side"], "far")
            self.assertIsNone(chain.analyze([], 10, "near", NET, detail)["opponent"])
            self.assertIsNone(chain.analyze([], 10, "near", NET,
                              lambda p: [] if p is first else action(460, 9, True))["opponent"])

    def test_isolated_windup_needs_no_receiver_and_cannot_regrade(self):
        point = dict(time_s=9, x=460, y=120, vx=1.2, vy=.2, change=2)
        poses = action(460, 9, True)
        poses = [dict(p, balls=[]) for p in poses]
        for wide, close in [(poses, []), ([], poses), (poses, poses)]:
            hits = list(night_swing.isolated(wide, [point], 10, "near", NET, lambda p: close))
            self.assertEqual(len(hits), 1)
            self.assertEqual(bool(hits[0]["wide"]), bool(wide))
            self.assertEqual(bool(hits[0]["close"]), bool(close))
            evidence = chain.analyze(wide, 10, "near", NET, lambda p: close)
            self.assertIsNone(evidence["opponent"])
            self.assertEqual(chain.suggestion(BASE, evidence)["result"], "in_play")
        for wrong in [dict(point, time_s=10), dict(point, change=.1), dict(point, vy=-1)]:
            self.assertFalse(list(night_swing.isolated(poses, [wrong], 10, "near", NET,
                                                      lambda p: self.fail("unexpected crop"))))

    def test_review_only_and_no_grading_by_absence(self):
        evidence = dict(opponent={"hit": {}}, sequence=None)
        original = dict(BASE, action="freeball", result="perfect")
        before = deepcopy(original)
        self.assertEqual(chain.suggestion(original, evidence), dict(action="defense", result=None))
        self.assertEqual(original, before)
        for key in ("pending", "uncertain"):
            self.assertEqual(chain.suggestion(dict(original, **{key: True}), evidence),
                             dict(action="freeball", result="perfect"))
        evidence.update(opponent=None, sequence=dict(attack=True))
        for grade in ("perfect", "error", "overpass", "positive"):
            self.assertEqual(chain.suggestion(dict(BASE, result=grade), evidence),
                             dict(action="defense", result=grade))
        self.assertEqual(chain.suggestion(original, evidence)["action"], "freeball")


class Storage(unittest.TestCase):
    item = dict(time_s=5, start=4., end=8.)

    def test_deciding_set_switch_preserves_default_and_net(self):
        profile = dict(net=[0, 180, 640, 180], sides={"3": "near"}, orange=True,
                       rally_sides={"r12": "far", "r13": "invalid"})
        for rally, expected in (("r11", "near"), ("r12", "far")):
            self.assertEqual(night_swing.geometry(profile, dict(set=3, rally=rally)), (expected, NET))
        with self.assertRaises(ValueError):
            night_swing.geometry(profile, dict(set=3, rally="r13"))

    def test_boundaries_and_empty_intervals(self):
        self.assertEqual(swing_frames.interval(self.item), (4., 8.))
        with self.assertRaises(ValueError):
            swing_frames.interval(dict(self.item, start=10))
        with patch.object(swing_frames, "digest", return_value="weights"):
            detector = swing_frames.Detector(Path("absent"), cached_only=True)
            self.assertEqual(detector.scan(None, "lock", dict(self.item, time_s=4., end=4.1)), [])

    def test_cache_integrity_and_offline_replay(self):
        with tempfile.TemporaryDirectory() as root, patch.object(swing_frames, "digest", return_value="v"):
            detector = swing_frames.Detector(Path(root), cached_only=True)
            with self.assertRaisesRegex(ValueError, "missing court"):
                detector.scan(None, "video", self.item)
            detector.cached_only = False
            detector.models = (None, None)
            with patch.object(swing_frames, "observations", return_value=path()):
                detector.scan(None, "video", self.item)
            detector.cached_only = True
            self.assertEqual(detector.scan(None, "video", self.item), path())
            with self.assertRaisesRegex(ValueError, "missing court"):
                detector.scan(None, "other", self.item)
            with self.assertRaisesRegex(ValueError, "missing detail"):
                Detail(detector).scan(None, "video", self.item, dict(time_s=5, x=200, y=120))
            file, = Path(root).glob("*.json")
            file.write_text(encode(dict(read(file), frames=[])))
            with self.assertRaisesRegex(ValueError, "changed court"):
                detector.scan(None, "video", self.item)

    def test_no_invented_sheet_when_flight_missing(self):
        evidence = chain.analyze([], 5, "near", NET, detail)
        self.assertFalse(night_swing.sheet(None, self.item, evidence, None))


if __name__ == "__main__":
    unittest.main()
