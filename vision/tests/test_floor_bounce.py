"""Synthetic floor impacts and low passes. No videos, labels or models needed."""

from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import floor_bounce as floor
import floor_video
import night_reception as night
from paired_review import encode, read
from test_first_receiver import FLIGHT, HIT, ROW, TRACK, frames, person
from test_team_sequence import NET, PROFILE, UNKNOWN

IMPACT = dict(HIT, size=14., changed=.03)
CLEAR = frames(person(500, (460, 243)))
NO_LINK = dict(reason="no_link")


def sample(vx=6., vy=-10.):
    return [[t, [[400+vx*i, 220+vy*i, .95, 14.] if i > 0 else [*balls[0], 14.]]]
            for i, (t, balls) in enumerate(FLIGHT, -6)]


def evidence(**kwargs):
    return dict(dict(samples=sample(), candidates=[IMPACT]), **kwargs)


def analyze(obs=None, poses=CLEAR, wide=(), side="near", local=FLIGHT):
    return floor.analyze(obs or evidence(), poses, wide, local, ROW, HIT, side, NET)


class FloorTest(unittest.TestCase):
    def test_only_unassigned_no_link_replay_changes(self):
        result = analyze()
        self.assertEqual(result["reason"], "floor_rebound")
        moved = floor.route(UNKNOWN, NO_LINK, result)
        self.assertTrue(moved["reserve"])
        self.assertFalse(UNKNOWN["reserve"])
        self.assertEqual(moved["time_s"], HIT["time_s"])
        for name in ("target", "other", "away"):
            prior = dict(receiver=name)
            self.assertIs(floor.route(prior, NO_LINK, result), prior)
        for link in ("first_of_pair", "uncertain_first", "possible_target_first", "ambiguous_link"):
            self.assertIs(floor.route(UNKNOWN, dict(reason=link), result), UNKNOWN)

    def test_low_dig_leg_and_pose_gap_keep_replay(self):
        foot = dict(person(405, (460, 110), conf=0.), box=[380, 113, 420, 217])
        for poses in ([], CLEAR[:5], frames(foot), frames(person(455, (401, 223)))):
            result = analyze(poses=poses)
            self.assertEqual(result["reason"], "possible_contact")
            self.assertFalse(floor.route(UNKNOWN, NO_LINK, result)["reserve"])

    def test_touch_before_floor_is_still_possible_reception(self):
        poses = frames(person(500, (460, 243)))
        for frame in poses[:2]:
            frame["people"].append(person(360, (365, 142)))
        self.assertEqual(analyze(poses=poses)["reason"], "earlier_contact")
        previous = [[t-.64, balls] for t, balls in sample()]
        self.assertEqual(analyze(wide=previous+sample())["reason"], "earlier_turn")

    def test_requires_consistent_motion_on_both_sides(self):
        for samples in ([], sample()[:9], sample(vx=-7), sample(vy=-25), sample(vy=4)):
            self.assertIsNone(floor.rebound(samples, IMPACT))
        self.assertEqual(analyze(evidence(samples=[]), wide=sample())["reason"], "floor_rebound")

    def test_only_a_clear_opposing_near_side_turn_can_be_ignored(self):
        def verify(previous, side="far", server="opponent"):
            net = [180, 300, 1100, 300] if side == "far" else NET
            with patch.object(floor, "bends", return_value=previous):
                return floor.analyze(evidence(), CLEAR, [], FLIGHT, ROW, HIT, side, net, server)

        near = dict(IMPACT, time_s=1.36, y=410.)
        far = dict(near, y=130.)
        valid = verify([near])
        self.assertEqual(valid["reason"], "floor_rebound")
        self.assertEqual(valid["opponent_turn"], near)
        for check in (verify([near], server=None), verify([near], server="own"), verify([near, far]),
                      verify([far]), verify([dict(near, y=310.)]), verify([far], side="near")):
            self.assertEqual(check["reason"], "earlier_turn")

    def test_background_missing_ambiguous_peak_or_wrong_side_keeps_replay(self):
        for candidates in ([], [IMPACT]*2, [dict(IMPACT, x=640)], [dict(IMPACT, changed=None)],
                           [dict(IMPACT, changed=.25)]):
            result = analyze(evidence(candidates=candidates))
            self.assertIs(floor.route(UNKNOWN, NO_LINK, result), UNKNOWN)
        below = evidence(candidates=[dict(IMPACT, y=240.)])
        self.assertEqual(analyze(below, side="far")["reason"], "wrong_side")


    def test_crop_only_recovery_needs_both_legs_and_clear_background(self):
        obs = evidence(samples=[], candidates=[dict(IMPACT, source="crop")])
        self.assertEqual(analyze(obs)["reason"], "floor_rebound")
        self.assertEqual(analyze(obs, local=FLIGHT[:8])["reason"], "uncertain_rebound")
        obs["candidates"][0]["changed"] = .9
        self.assertEqual(analyze(obs)["reason"], "obstructed")

    @unittest.skipUnless(find_spec("cv2"), "optional local video stack")
    def test_video_clock_clearance_and_crop_fallback(self):
        import numpy as np
        image = np.zeros((540, 960, 3), dtype=np.uint8)
        cap = Mock()
        cap.set.side_effect = lambda prop, pos: setattr(cap, "start", pos) or True
        cap.get.side_effect = lambda prop: 300 if prop == 7 else cap.start
        cap.retrieve.return_value = (True, image)
        reader = SimpleNamespace(capture=cap, fps=50., offset=.1)
        obs = floor_video.observe(reader, HIT, [], TRACK)
        point, = obs["candidates"]
        self.assertEqual(point["source"], "crop")
        self.assertEqual(point["changed"], 0.)
        self.assertIn([HIT["time_s"], []], obs["samples"])
        self.assertEqual(analyze(obs)["reason"], "floor_rebound")
        self.assertEqual(analyze(obs, local=[])["reason"], "uncertain_rebound")
        frames = [(2.1+i*.04, image if i < 0 else 255-image) for i in range(-7, 8)]
        self.assertEqual(floor_video.background(frames, point), 1.)
        self.assertIsNone(floor_video.background(frames[:7], point))
        self.assertIsNone(floor_video.background(frames, dict(point, x=1.)))
        cap.grab.return_value = False
        with self.assertRaisesRegex(ValueError, "incomplete bounce"):
            floor_video.observe(reader, HIT, [], TRACK)

    def test_opt_in_only_preserves_legacy_cache_and_prior_actions(self):
        reader = SimpleNamespace(fps=25., offset=0., capture=None)
        with TemporaryDirectory() as tmp, patch.object(night, "WEIGHTS", Path(__file__)), \
                patch.object(night.receiver_pose, "WEIGHTS", Path(__file__)), \
                patch.object(night, "observe", return_value=FLIGHT), patch.object(night, "load_ball_model"), \
                patch.object(night.receiver_pose, "load_pose"), patch.object(night, "attribute", return_value=UNKNOWN), \
                patch.object(night.receiver_pose, "observe_arms", return_value=CLEAR), \
                patch.object(night.sequence_video, "observe", return_value=sample()), \
                patch.object(night.floor_video, "observe", return_value=evidence()) as motion:
            args = (reader, [ROW], {"r1": TRACK}, Path(tmp), "video")
            options = dict(team_profile=PROFILE, check_floor=True)
            with self.assertRaisesRegex(ValueError, "requires team profile"):
                night.scan(*args, check_floor=True)
            legacy = night.scan(*args, team_profile=PROFILE)
            self.assertNotIn("floor_rules", legacy)
            with self.assertRaisesRegex(ValueError, "missing floor"):
                night.scan(*args, **options, cached_only=True)
            motion.assert_not_called()
            updated = night.scan(*args, **options)
            self.assertEqual(updated, night.scan(*args, **options, cached_only=True))
            self.assertEqual(legacy, night.scan(*args, team_profile=PROFILE, cached_only=True))
            motion.assert_called_once()
            self.assertEqual(len(night.queues(legacy, {"r1": [[]]})["items"]), 1)
            changed = night.queues(updated, {"r1": [[]]})
            self.assertEqual(changed["items"], [])
            self.assertEqual(changed["reserve"][0]["attribution"]["reason"], "floor_rebound")
            self.assertEqual(night.queues(updated, {"r1": [[{"action": "reception"}]]}),
                             dict(items=[], reserve=[]))
            path, = Path(tmp).glob("floor-*.json")
            path.write_text(encode(dict(read(path), observation={})))
            with self.assertRaisesRegex(ValueError, "invalid floor"):
                night.scan(*args, **options, cached_only=True)


if __name__ == "__main__":
    unittest.main()
