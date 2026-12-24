"""Occlusion routing uses video evidence only and leaves unresolved contacts visible."""

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import night_reception as night
import receiver_actor as actor
import receiver_gap as gap
import receiver_identity as jersey
import receiver_overhead as overhead
from paired_review import encode, read
from test_first_receiver import FLIGHT, HIT, ROW, TRACK, frames, person

MISSING = dict(receiver="unknown", reserve=False, reason="pose_gap")
NUMBER = [0., 1., 0., 0.]
OTHER = [0., 0., 0., 1.]


def sequence(target, other=None, *, one_side=False):
    poses, scores = [], []
    for t, _ in FLIGHT:
        people, ids = [], []
        if target and abs(t-HIT["time_s"]) >= .075 and (not one_side or t < HIT["time_s"]):
            people.append(deepcopy(target))
            ids.append(NUMBER)
        if other:
            people.append(deepcopy(other))
            ids.append(OTHER)
        poses.append(dict(t=t, people=people))
        scores.append(ids)
    return poses, scores


class ReceiverGapTest(unittest.TestCase):
    def setUp(self):
        self.target = person(400, (378, 253))
        self.other = person(459, (400, 220))
        self.poses, self.readings = sequence(self.target, self.other)

    def test_interpolate_without_using_contact_box(self):
        before = deepcopy((TRACK, self.poses, self.readings))
        track = deepcopy(TRACK)
        track["samples"].insert(1, dict(t=1.96, box=self.other["box"], supported=True))
        decision = gap.recover(FLIGHT, self.poses, self.readings, track, .14, HIT, MISSING)
        self.assertEqual(decision["receiver"], "other")
        self.assertTrue(decision["reserve"])
        self.assertEqual(decision["box"], self.other["box"])
        self.assertTrue(decision["numbered"])
        self.assertLess(decision["anchors"][0], HIT["time_s"])
        self.assertGreater(decision["anchors"][1], HIT["time_s"])
        self.assertEqual(before, (TRACK, self.poses, self.readings))

    def test_motion_can_recover_a_missing_track_sample(self):
        poses = frames(person(400, (400, 220)))
        readings = [[None] for _ in poses]
        track = deepcopy(TRACK)
        track["samples"][0]["t"] -= .10
        track["samples"][1]["t"] += .10
        self.assertIsNone(gap.tracked_box(track, .14, HIT["time_s"]))
        decision = gap.recover(FLIGHT, poses, readings, track, .14, HIT, MISSING)
        self.assertEqual(decision["reason"], "gap_target")
        self.assertFalse(decision["reserve"])
        self.assertFalse(decision["numbered"])

    def test_missing_arms_or_no_turn_is_not_negative_evidence(self):
        pp, nn = sequence(self.target)
        for resolve in (gap.recover, actor.resolve, overhead.resolve):
            for obs, poses, scores in ((FLIGHT, pp, nn), ([], self.poses, self.readings)):
                self.assertIs(resolve(obs, poses, scores, TRACK, .14, HIT, MISSING), MISSING)

    def test_never_replace_a_previous_decision(self):
        for resolve in (gap.recover, actor.resolve, overhead.resolve):
            for receiver in ("target", "other", "away"):
                prior = dict(receiver=receiver, reserve=receiver != "target")
                self.assertIs(resolve(FLIGHT, self.poses, self.readings, TRACK, .14, HIT, prior), prior)

    def test_number_cannot_overrule_consistent_motion_elsewhere(self):
        pp, nn = sequence(self.target, self.other)
        readings = [[NUMBER if p == self.other else None for p in f["people"]] for f in pp]
        anchors = gap.identify(pp, readings, TRACK, .14, HIT["time_s"])
        self.assertFalse(anchors[2])
        self.assertEqual(anchors[0][1], self.target["box"])
        self.assertEqual(anchors[1][1], self.target["box"])

    def test_neither_a_single_hand_nor_competing_arms_are_decisive(self):
        poses, scores = sequence(self.target)
        poses[6]["people"].append(self.other)
        scores[6].append(OTHER)
        self.assertIs(gap.recover(FLIGHT, poses, scores, TRACK, .14, HIT, MISSING), MISSING)
        pp = frames(person(400, (400, 220)), self.other)
        nn = [[NUMBER, OTHER] for _ in pp]
        for resolve in (gap.recover, actor.resolve):
            self.assertIs(resolve(FLIGHT, pp, nn, TRACK, .14, HIT, MISSING), MISSING)

    def test_one_side_needs_a_simultaneous_distinct_number(self):
        poses, scores = sequence(self.target, self.other, one_side=True)
        self.assertIs(gap.recover(FLIGHT, poses, scores, TRACK, .14, HIT, MISSING), MISSING)
        result = actor.resolve(FLIGHT, poses, scores, TRACK, .14, HIT, MISSING)
        self.assertEqual(result["reason"], "actor_other")
        self.assertTrue(result["reserve"])
        self.assertEqual(result["box"], self.other["box"])
        scores[6][-1] = NUMBER
        self.assertIs(actor.resolve(FLIGHT, poses, scores, TRACK, .14, HIT, MISSING), MISSING)
        for i in range(len(scores)):
            scores[i] = [None]*len(scores[i])
        self.assertIs(actor.resolve(FLIGHT, poses, scores, TRACK, .14, HIT, MISSING), MISSING)

    def test_reciprocal_path_stops_after_long_gap(self):
        poses = frames(self.target)
        for frame in poses[4:8]:
            frame["people"].clear()
        self.assertEqual(set(actor.follow(poses, 3, 0)), set(range(4)))

    def test_follow_numbered_receiver_even_when_another_player_enters(self):
        pp = frames(person(400, (400, 220)))
        nn = [[NUMBER] for _ in pp]
        pp[3]["people"].append(person(470, (490, 255)))
        nn[3].append(OTHER)
        decision = actor.resolve(FLIGHT, pp, nn, TRACK, .14, HIT, MISSING)
        self.assertEqual(decision["reason"], "actor_target")
        self.assertFalse(decision["reserve"])

    def test_overhead_requires_motion_and_no_conflicting_number(self):
        pp, nn = sequence(self.target, self.other)
        for frame in pp:
            p = frame["people"][-1]
            for joint in p["joints"][:2]:
                joint[1] = 241
        self.assertIs(overhead.resolve(FLIGHT, pp, nn, TRACK, .14, HIT, MISSING), MISSING)
        for frame in pp:
            for joint in frame["people"][-1]["joints"][4:]:
                joint[1] -= (frame["t"]-HIT["time_s"])*85
        result = overhead.resolve(FLIGHT, pp, nn, TRACK, .14, HIT, MISSING)
        self.assertEqual(result["reason"], "overhead_other")
        nn[6][-1] = NUMBER
        self.assertIs(overhead.resolve(FLIGHT, pp, nn, TRACK, .14, HIT, MISSING), MISSING)

    def test_number_crops_follow_video_clock_and_preserve_person_order(self):
        cap = Mock()
        cap.get.side_effect = {1: 5, 3: 1920, 4: 1080, 7: 100}.get
        cap.retrieve.side_effect = [(True, "first"), (True, "last")]
        reader = SimpleNamespace(capture=cap, offset=.14, fps=25.)
        pp = [dict(t=.34, people=[dict(box=[1, 2, 4, 8]), self.target]),
              dict(t=.42, people=[self.other])]
        with patch.object(jersey.jersey, "patch", side_effect=lambda frame, rect: frame), \
                patch.object(jersey.jersey, "predict", return_value=[NUMBER, OTHER]) as predict:
            result = jersey.numbers(reader, pp, "model")
        self.assertEqual(result, [[None, NUMBER], [OTHER]])
        cap.set.assert_called_once_with(1, 5)
        self.assertEqual(cap.grab.call_count, 3)
        predict.assert_called_once_with("model", ["first", "last"])
        cap.grab.return_value = False
        with self.assertRaisesRegex(ValueError, "incomplete receiver window"):
            jersey.numbers(reader, pp, "model")

    def test_jersey_cache_locked_to_poses_and_source(self):
        with TemporaryDirectory() as tmp, patch.object(jersey, "WEIGHTS", Path(__file__)), \
                patch.object(jersey, "load") as load, patch.object(jersey, "numbers", return_value=self.readings):
            cache = night.IdentityCache(None, Path(tmp), False)
            self.assertEqual(cache.window("k", self.poses), self.readings)
            reuse = night.IdentityCache(None, Path(tmp), True)
            self.assertEqual(reuse.window("k", self.poses), self.readings)
            load.assert_called_once()
            for key, poses in (("x", self.poses), ("k", self.poses[:-1])):
                with self.assertRaisesRegex(ValueError, "missing receiver numbers"):
                    reuse.window(key, poses)
            path, = Path(tmp).glob("numbers-*.json")
            path.write_text(encode(dict(read(path), scores=[])))
            with self.assertRaisesRegex(ValueError, "invalid receiver numbers"):
                reuse.window("k", self.poses)

    def test_cli_mode_does_not_change_base_ball_or_pose_cache(self):
        reader = SimpleNamespace(fps=25., offset=.14, capture=None)
        with TemporaryDirectory() as tmp, patch.object(night, "WEIGHTS", Path(__file__)), \
                patch.object(night.receiver_pose, "WEIGHTS", Path(__file__)), \
                patch.object(jersey, "WEIGHTS", Path(__file__)), patch.object(jersey, "load"), \
                patch.object(night, "observe", return_value=FLIGHT) as scan, patch.object(night, "load_ball_model"), \
                patch.object(night.receiver_pose, "load_pose"), \
                patch.object(night.receiver_pose, "observe_arms", return_value=self.poses) as pose, \
                patch.object(jersey, "numbers", return_value=self.readings) as numbers, \
                patch.object(night, "attribute", return_value=MISSING):
            args = (reader, [ROW], {"r1": TRACK}, Path(tmp), "video")
            legacy = night.scan(*args, first_receiver=True)
            numbers.assert_not_called()
            self.assertNotIn("gap_rules", legacy)
            with self.assertRaisesRegex(ValueError, "missing receiver numbers"):
                night.scan(*args, recover_gaps=True, cached_only=True)
            result = night.scan(*args, recover_gaps=True)
            self.assertIn("gap_rules", result)
            self.assertEqual(result["rows"][0]["proposal"]["attribution"]["reason"], "gap_other")
            self.assertEqual(result, night.scan(*args, recover_gaps=True, cached_only=True))
            self.assertEqual(legacy, night.scan(*args, first_receiver=True, cached_only=True))
            for operation in (scan, pose, numbers):
                operation.assert_called_once()


if __name__ == "__main__":
    unittest.main()
