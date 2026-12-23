"""A receiver decision may change replay priority only, never the action log."""

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import first_receiver as owner
import night_reception as night
from paired_review import encode, read


HIT = dict(time_s=2.1, x=400., y=220.)
TRACK = dict(width=1280, height=720, samples=[
    dict(t=1.84, box=[372, 185, 412, 285], supported=True),
    dict(t=2.08, box=[388, 185, 428, 285], supported=True)])
FLIGHT = [[2.10+i*.04, [[400+6*i, 220-abs(i)*14, .95]]] for i in range(-6, 7)]
ROW = dict(id="r1", set=1, start=1., end=6., before=[0, 0], after=[1, 0])


def person(x, arms, conf=.94):
    u, v = arms
    return dict(box=[x-20, 185, x+20, 285],
                joints=[[x-10, 205, conf], [x+10, 205, conf],
                        [u-6, v+6, conf], [u+6, v+6, conf],
                        [u-3, v, conf], [u+3, v, conf]])


def frames(*people):
    return [dict(t=t, people=list(people)) for t, _ in FLIGHT]


class FirstReceiverTest(unittest.TestCase):
    def result(self, *people):
        return owner.attribute(FLIGHT, frames(*people), TRACK, .14, HIT)

    def test_interpolate_in_container_time_and_scale(self):
        track = dict(TRACK, width=1920, height=1080)
        box = owner.tracked_box(track, .14, 2.10)
        self.assertAlmostEqual((box[0]+box[2])*.5, 400/1.5)
        self.assertIsNone(owner.tracked_box(track, .14, 2.5))

    def test_contact_below_shoulders_with_neighbour(self):
        target = person(400, (400, 220))
        other = person(453, (445, 222))
        res = self.result(other, target)
        self.assertFalse(res["reserve"])
        self.assertEqual(res["receiver"], "target")
        self.assertFalse(self.result(person(450, (400, 220)), target)["reserve"])

    def test_other_receiver_localized_on_turn(self):
        other = person(446, (400, 220))
        res = self.result(person(400, (381, 251)), other)
        self.assertTrue(res["reserve"])
        self.assertEqual(res["receiver"], "other")
        self.assertEqual(res["box"], other["box"])
        self.assertAlmostEqual(res["time_s"], 2.1, delta=.06)

    def test_later_set_does_not_change_the_first_receiver(self):
        early = frames(person(400, (380, 260)), person(450, (400, 220)))
        late = frames(person(400, (400, 220)))
        poses = early[:4]+late[4:]
        with patch.object(owner, "turns", return_value=[(1.91, 400, 220), (2.1, 400, 220)]):
            res = owner.attribute(FLIGHT, poses, TRACK, .14, HIT)
            self.assertEqual(res["receiver"], "other")
            self.assertAlmostEqual(res["time_s"], 1.91)

    def test_unconnected_turn_cannot_supply_a_receiver(self):
        remote = [[t+.25, [[x+115, y, q] for x, y, q in points]] for t, points in FLIGHT[3:]]
        nearby = dict(HIT, time_s=2.35, x=515)
        self.assertTrue(list(owner.turns(remote, nearby, 100)))
        self.assertEqual(list(owner.turns(remote, HIT, 100)), [])

    def test_wrist_gap_or_missing_target_keeps_review(self):
        for target in ([], [person(400, (400, 260), conf=.04)]):
            res = self.result(*target, person(460, (400, 220)))
            self.assertEqual(res["receiver"], "unknown")
            self.assertFalse(res["reserve"])
        lost = dict(TRACK, samples=[])
        self.assertFalse(owner.attribute(FLIGHT, [], lost, .14, HIT)["reserve"])

    def test_one_sighting_is_insufficient_to_assign_to_another_player(self):
        poses = frames(person(400, (390, 239)))
        poses[6]["people"].append(person(445, (400, 220)))
        data = owner.evidence(poses, TRACK, .14, 2.1, 400, 220)
        self.assertIsNone(data["box"])

    def test_resting_player_and_unclear_receiver(self):
        player = person(400, (400, 248))
        player["joints"][4:] = [[384, 248, .9], [416, 248, .9]]
        res = self.result(player)
        self.assertTrue(res["reserve"])
        self.assertEqual(res["receiver"], "away")
        self.assertNotIn("box", res)

    def test_partition_preserves_original_actions_and_unknowns(self):
        rows = [dict(id="r"+str(i), proposal=dict(rally="r"+str(i), attribution=dict(reserve=flag)))
                for i, flag in enumerate([False, True, True])]
        views = {"r0": [[dict(action="attack")]], "r1": [[]], "r2": [[dict(action="reception")]]}
        original = deepcopy((views, rows))
        result = night.queues(dict(rows=rows, receiver_rules="sealed"), views)
        self.assertEqual([x["rally"] for x in result["items"]], ["r0"])
        self.assertEqual([x["rally"] for x in result["reserve"]], ["r1"])
        self.assertEqual((views, rows), original)
        self.assertNotIn("reserve", night.queues(dict(rows=rows), views))

    def test_optional_cache_is_verified_and_ball_observations_reused(self):
        reader = SimpleNamespace(fps=25., offset=.14, capture=None)
        with TemporaryDirectory() as tmp, patch.object(night, "WEIGHTS", Path(__file__)), \
                patch.object(night.receiver_pose, "WEIGHTS", Path(__file__)), \
                patch.object(night, "observe", return_value=FLIGHT) as scan, \
                patch.object(night, "load_ball_model"), patch.object(night.receiver_pose, "load_pose") as model, \
                patch.object(night.receiver_pose, "observe_arms", return_value=frames(person(400, (400, 220)))):
            cache = Path(tmp)
            args = (reader, [ROW], {"r1": TRACK}, cache, "source")
            before = night.scan(*args)
            self.assertNotIn("receiver_rules", before)
            with self.assertRaisesRegex(ValueError, "missing receiver"):
                night.scan(*args, first_receiver=True, cached_only=True)
            model.assert_not_called()
            result = night.scan(*args, first_receiver=True)
            self.assertEqual(result, night.scan(*args, first_receiver=True, cached_only=True))
            self.assertEqual(result["rows"][0]["proposal"]["attribution"]["receiver"], "target")
            self.assertEqual(before, night.scan(*args))
            model.assert_called_once()
            scan.assert_called_once()
            path, = cache.glob("arms-*.json")
            path.write_text(encode(dict(read(path), poses=[])))
            with self.assertRaisesRegex(ValueError, "invalid receiver"):
                night.scan(*args, first_receiver=True, cached_only=True)


if __name__ == "__main__":
    unittest.main()
