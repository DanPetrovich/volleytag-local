"""Independent player evidence. Synthetic 25 Hz clips without media or model dependencies."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import contact_owner as owner
import contact_pose
import contact_zoom
from contact_retry import Retry, retry
from night_swing import review
from owner_review import OwnerReview, displaced
from paired_review import read
from test_swing_chain import BASE, NET, detail, path

POINT = dict(time_s=10, x=540, y=290)
KICK = dict(time_s=10, x=605, y=395)


def player(i, label=1, kick=False, moving=True, dx=0):
    active = abs(i) < 3 or not moving
    wrist = 290 if active and not kick else 362
    foot = (588, 395) if kick and active else (525, 457)
    marks = [(475, 280), (525, 280), (475, 330), (520, 325), (465, 360), (540, wrist),
             (480, 358), (520, 358), (485, 405), (552, 399), (480, 457), foot]
    return dict(box=[448+dx, 235, 590+dx, 470], clipped=False,
                number=[float(j == label) for j in range(4)], shoe=0.,
                joints=[[x+dx, y, .99] for x, y in marks])


def poses(**kw):
    return [dict(t=10+i/25, people=[player(i, **kw)], direct=[]) for i in range(-10, 11)]


def check(frames, point=POINT, orange=True):
    return owner.attribute(frames, point, "near", NET, orange)


class Association(unittest.TestCase):
    def test_partial_number_and_independent_peer(self):
        for label, expected in [(1, "51"), (2, "57"), (3, "other")]:
            frames = poses(label=label)
            for f in frames[4:]:
                f["people"][0]["number"] = [1, 0, 0, 0]
            before = deepcopy(frames)
            r = check(frames)
            self.assertEqual((r["player"], r["part"]), (expected, "arm"))
            self.assertEqual(frames, before)
            self.assertEqual(owner.attribute(frames, POINT, "far", NET, True)["player"], "unknown")

    def test_foot_needs_repeated_lift_and_relative_movement(self):
        frames = poses(kick=True)
        for f in frames[9:12]:
            f["people"][0]["joints"][11][2] = .01
        self.assertEqual(check(frames, KICK)["part"], "foot")
        self.assertEqual(check(frames, KICK)["player"], "51")
        self.assertEqual(check(poses(kick=True, moving=False), KICK)["player"], "unknown")
        self.assertEqual(check(poses(), dict(KICK, x=525, y=457))["player"], "unknown")
        self.assertEqual(check(poses(kick=True, label=2), KICK)["player"], "57")

    def test_conflict_or_static_arms_and_no_number(self):
        self.assertEqual(check(poses(moving=False))["player"], "unknown")
        self.assertEqual(check(poses(label=0))["player"], "unknown")
        frames = poses()
        for f in frames[:10]:
            f["people"][0]["number"] = [0, 0, 1, 0]
        self.assertEqual(check(frames)["player"], "unknown")
        self.assertEqual(check(frames[:2])["player"], "unknown")

    def test_shoes_alone_or_direct_alone_are_not_enough(self):
        frames = poses(label=0)
        for f in frames:
            f["direct"] = [(f["people"][0]["box"], .9)]
        self.assertEqual(check(frames)["player"], "unknown")
        for f in frames:
            f["people"][0]["shoe"] = .92
        self.assertEqual(check(frames)["player"], "51")
        self.assertEqual(check(frames, orange=False)["player"], "unknown")
        for f in frames:
            f["direct"] = []
        self.assertEqual(check(frames)["player"], "unknown")

    def test_same_hand_two_players_remains_unknown(self):
        frames = poses()
        for i, f in enumerate(frames):
            peer = player(i-10, label=2, dx=92)
            peer["joints"][4][:2] = [540, 290 if abs(i-10) < 3 else 375]
            f["people"].append(peer)
        self.assertEqual(check(frames)["reason"], "competing")
        self.assertEqual(owner.resolve(frames, POINT, "near", NET, True, lambda: self.fail())["player"],
                         "unknown")

    def test_strong_shoe_does_not_override_a_repeated_57(self):
        frames = poses(label=2)
        for f in frames:
            p = f["people"][0]
            p.update(shoe=.99)
            f["direct"] = [(p["box"], .9)]
        self.assertEqual(check(frames)["player"], "unknown")

    def test_track_extension_stops_at_time_gap_or_rival(self):
        frames = poses()
        self.assertEqual(len(owner.extend(frames, {5: 0})), len(frames))
        frames[4]["people"].append(player(-6, label=2, dx=54))
        frames[6]["t"] += .2
        self.assertEqual(owner.extend(frames, {5: 0}), {5: 0})

    def test_second_view_aligns_only_same_body_and_clock(self):
        wide = poses()
        for f in wide:
            for j in f["people"][0]["joints"][4:6]:
                j[2] = 0
        detail_poses = poses(label=0)
        def resolve():
            return owner.resolve(wide, POINT, "near", NET, True, lambda: detail_poses)

        self.assertEqual(resolve()["player"], "51")
        self.assertEqual(resolve()["reason"], "second_view")
        for f in wide:
            f["t"] += 1
        self.assertEqual(resolve()["player"], "unknown")
        for f in wide:
            f["t"] -= 1
            f["people"][0]["box"] = [300, 235, 416, 470]
        self.assertEqual(resolve()["player"], "unknown")


class Integration(unittest.TestCase):
    item = dict(BASE, set=1, rally="r1", start=8, end=13, time_s=10)

    def test_never_use_floor_or_fill_missing_turn_by_proximity(self):
        inspector = OwnerReview.__new__(OwnerReview)
        inspector.offset_search = True
        for reason in ("possible_floor", "competing", "insufficient"):
            r = inspector.review(None, None, self.item, {}, "near", NET, [], [], None,
                                 dict(status=reason, point=POINT), lambda p: self.fail())
            self.assertEqual(r["player"], "unknown")
            self.assertIsNone(r["point"])

    def test_missing_turn_recovery_needs_a_single_supported_contact(self):
        point = dict(POINT, size=17)
        def find():
            return displaced([], [], 10.36, lambda p: [], "near", NET)

        with patch("owner_review.bends", return_value=[point]), \
                patch("owner_review.locate", return_value=(point, "flight")) as detect:
            self.assertEqual(find(), point)
            detect.return_value = (dict(point, x=200), "flight")
            self.assertIsNone(find())
            detect.return_value = (point, "possible_floor")
            self.assertIsNone(find())
        with patch("owner_review.bends", return_value=[]), patch("owner_review.locate") as detect:
            detect.side_effect = [(point, "flight"), (None, "insufficient")]
            self.assertEqual(find(), point)
            detect.side_effect = [(point, "flight"), (dict(point, time_s=10.72), "flight")]
            self.assertIsNone(find())

    def test_nearby_teammate_cannot_replace_the_proposal(self):
        inspector = OwnerReview.__new__(OwnerReview)
        inspector.offset_search = True
        for label in ("57", "other", "unknown", "51"):
            result = dict(player=label, part="arm", reason="linked")
            with patch("owner_review.displaced", return_value=POINT), \
                    patch.object(inspector, "inspect", return_value=result):
                r = inspector.review(None, None, self.item, {"orange": True}, "near", NET, [], [],
                                     None, dict(status="insufficient"), None)
            self.assertEqual(r["player"], "51" if label == "51" else "unknown")
            self.assertEqual(bool(r["point"]), label == "51")

    def test_identity_does_not_change_action_or_selection(self):
        profile = dict(sides={"1": "near"}, net=[0, 180, 640, 180], orange=True)
        with patch("night_swing.Detector") as detector, patch("night_swing.Detail") as zoom, \
                patch("night_swing.OwnerReview") as inspector:
            detector.scan.return_value = path()
            zoom.scan.side_effect = lambda v, lock, x, p: detail(p)
            inspector.review.return_value = dict(player="57", part="arm")
            args = (None, "lock", self.item, profile, detector, zoom)
            original = review(*args, repair=True)
            after = review(*args, owner=inspector)
            self.assertEqual(after.pop("owner")["player"], "57")
            self.assertFalse(after.pop("supported_51"))
            self.assertEqual(original, after)

    def test_follow_up_never_inherits_first_player_or_trusts_one_source(self):
        profile = dict(sides={"1": "near"}, net=[0, 180, 640, 180], orange=True)
        with patch("night_swing.Detector") as detector, patch("night_swing.Detail") as zoom, \
                patch("night_swing.OwnerReview") as inspector:
            detector.scan.return_value = path()
            zoom.scan.side_effect = lambda v, lock, x, p: detail(p)
            first = check(poses())
            inspector.review.return_value = dict(first, votes=dict(first["votes"], detector=4))
            inspector.inspect.side_effect = [check(poses(label=2)), first]
            row = review(None, "lock", self.item, profile, detector, zoom, owner=inspector,
                         team_owners=True)
            self.assertTrue(row["supported_51"])
            parts = row["continuation"]
            self.assertEqual(parts["second"]["owner"]["player"], "57")
            self.assertEqual(parts["third"]["owner"]["player"], "51")
            self.assertFalse(parts["third"]["supported_51"])
            for name in parts:
                self.assertEqual(parts[name]["owner"]["point"], row["evidence"]["sequence"][name])

    def test_retry_respects_identity_and_competing_hands(self):
        unknown = dict(player="unknown", reason="no_limb", part=None)
        again = retry(unknown, poses(kick=True), KICK, "near", NET, True)
        self.assertEqual((again["part"], again["player"]), ("foot", "51"))
        for reason in ("possible_floor", "linked", "competing", "insufficient"):
            self.assertIsNone(retry(dict(unknown, reason=reason), poses(), POINT, "near", NET, True))
        hidden = dict(unknown, reason="identity", part="arm", box=[100, 200, 200, 400])
        self.assertIsNone(retry(hidden, poses(), POINT, "near", NET, True))
        self.assertIsNone(retry(hidden, poses(kick=True), KICK, "near", NET, True))
        hidden["box"] = player(0)["box"]
        self.assertEqual(retry(hidden, poses(), POINT, "near", NET, True)["player"], "51")

    def test_retry_rejects_misaligned_cached_observations(self):
        with patch("contact_retry.LimbCache") as cache, patch("contact_retry.digest", return_value="v"):
            cache.return_value.version = "base"
            cache.return_value.detector.cached_only = True
            cache.return_value.scan.return_value = poses()
            second = Retry(cache.return_value, Path("model.pt"))
            self.assertEqual(second.scan(None, "lock", self.item, POINT, poses()), poses())
            wrong = poses()
            wrong[0]["t"] += .04
            with self.assertRaisesRegex(ValueError, "mismatched second-pass"):
                second.scan(None, "lock", self.item, POINT, wrong)

    def test_keep_first_read_when_retry_succeeds(self):
        profile = dict(sides={"1": "near"}, net=[0, 180, 640, 180], orange=True)
        with patch("night_swing.Detector") as detector, patch("night_swing.Detail") as zoom, \
                patch("night_swing.OwnerReview") as inspector, patch("night_swing.Retry") as second:
            detector.scan.return_value = path()
            zoom.scan.side_effect = lambda v, lock, x, p: detail(p)
            first = dict(player="unknown", reason="no_limb", part=None, point=KICK, shifted=False)
            inspector.review.return_value = first
            second.scan.return_value = poses(kick=True)
            args = (None, "lock", self.item, profile, detector, zoom)
            after = review(*args, owner=inspector, retry_pose=second)
            self.assertEqual(after["owner_initial"], first)
            self.assertEqual(after["owner"]["part"], "foot")
            self.assertEqual(after["owner"]["reason"], "retry_pose")
            inspector.review.return_value = dict(first, reason="competing")
            self.assertNotIn("owner_initial", review(*args, owner=inspector, retry_pose=second))
            second.scan.assert_called_once()

    def test_cache_integrity_and_offline_replay(self):
        with tempfile.TemporaryDirectory() as root, patch("contact_pose.digest", return_value="v"):
            detector = type("Detector", (), dict(folder=Path(root), device="cpu", cached_only=True))
            d = contact_pose.LimbCache(detector)
            def scan():
                return d.scan(None, "film", self.item, POINT)

            with self.assertRaisesRegex(ValueError, "missing full limb"):
                scan()
            detector.cached_only = False
            d.models = ()
            with patch.object(contact_pose, "observe", return_value=poses()):
                self.assertEqual(scan(), poses())
            detector.cached_only = True
            self.assertEqual(scan(), poses())
            with self.assertRaisesRegex(ValueError, "missing appearance"):
                contact_zoom.ZoomCache(d).scan(None, "film", self.item, POINT, [], [])
            packet, = detector.folder.glob("*.json")
            self.assertIn("lock", read(packet))
            packet.write_text('{"rows":[],"lock":"bad"}')
            with self.assertRaisesRegex(ValueError, "changed full limb"):
                scan()
            with self.assertRaisesRegex(ValueError, "outside rally"):
                d.scan(None, "film", self.item, dict(POINT, time_s=20))
