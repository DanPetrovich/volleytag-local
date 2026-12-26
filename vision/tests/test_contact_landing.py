"""Synthetic landing paths. No video, weights, journal or inference libraries."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import contact_landing as landing
from landing_frames import CourtReadings, observe
from night_swing import review, sheet
from paired_review import read
from test_contact_owner import player, POINT
from test_swing_chain import BASE, NET, detail, path


def pose_window(label=1, drop=0, direct=False):
    frames = []
    for n in range(-20, 22):
        p = player(n, label=label)
        p["box"][3] -= drop*max(0., 1-abs(n)/7)
        boxes = [(list(p["box"]), .95)] if direct and n % 4 == 0 else []
        frames.append(dict(t=10+n/25, people=[p], direct=boxes))
    return frames


def at_net(frames, **kwargs):
    return landing.check(frames, None, POINT, "near", NET, True, **kwargs)


def readings(frames, box=(110, 216, 226, 467), number=1, shoe=0.):
    return [[dict(box=list(box), score=.90, shoe=shoe,
                  number=[float(i == number) for i in range(4)])]
            if j % 4 == 0 else [] for j in range(len(frames))]


class Tracks(unittest.TestCase):
    def test_identify_from_landing_only_without_changing_inputs(self):
        frames = pose_window(label=2, drop=80)
        for f in frames:
            if f["t"] < 10.36:
                f["people"][0]["number"] = [1., 0., 0., 0.]
        copy = deepcopy(frames)
        result = at_net(frames)
        self.assertEqual(result["player"], "57")
        self.assertGreater(result["foot_drop"], .2)
        self.assertGreater(result["after"]["number57"], 3)
        self.assertEqual(frames, copy)
        self.assertEqual(landing.check(frames, None, POINT, "far", NET, True)["player"], "unknown")

    def test_move_too_far_or_lose_the_body(self):
        frames = pose_window(label=2)
        for f in frames:
            if f["t"] > 10.12:
                f["people"] = [player(8, label=2, dx=200)]
        self.assertEqual(at_net(frames)["player"], "unknown")
        self.assertEqual(at_net(pose_window()[:26])["reason"], "no_track")

    def test_no_single_source_or_vote_doubling(self):
        frames = pose_window()
        self.assertEqual(at_net(frames)["player"], "unknown")
        frames = pose_window(direct=True)
        self.assertEqual(at_net(frames)["player"], "51")
        self.assertEqual(landing.check(frames, frames, POINT, "near", NET, True)["votes"],
                         at_net(frames)["votes"])
        other = pose_window(label=2)
        self.assertEqual(landing.check(frames, other, POINT, "near", NET, True)["reason"], "conflict")

    def test_competing_arms_are_not_resolved_by_their_numbers(self):
        frames = pose_window(label=2)
        for i, f in enumerate(frames):
            peer = player(i-20, label=1, dx=90)
            peer["joints"][5][0] = 540
            f["people"].append(peer)
        self.assertEqual(at_net(frames)["reason"], "competing")

    def test_tail_respects_borders_and_conflicting_numbers(self):
        frames = pose_window(label=0)
        self.assertIsNone(landing.later_window(dict(end=10.93), POINT, frames))
        item, _ = landing.later_window(dict(end=11.34), POINT, frames)
        self.assertEqual((item["start"], item["end"]), (10.86, 11.34))
        tail = [dict(t=10+n/25, people=[player(n, label=2)], direct=[]) for n in range(22, 38)]
        self.assertEqual(at_net(frames, tail=tail)["player"], "57")
        self.assertEqual(at_net(frames, tail=tail[4:])["player"], "unknown")
        self.assertEqual(at_net(pose_window(direct=True), tail=tail)["reason"], "conflict")
        for f in tail:
            f["people"][0]["clipped"] = True
        self.assertEqual(at_net(frames, tail=tail)["player"], "unknown")

    def test_another_confirmed_player_elsewhere(self):
        frames = pose_window(label=0)
        other = readings(frames)
        result = at_net(frames, readings=other)
        self.assertEqual((result["player"], result["reason"]), ("other", "elsewhere"))
        self.assertEqual(at_net(pose_window(direct=True), readings=other)["reason"], "conflict")
        other[20] = []
        self.assertEqual(at_net(frames, readings=other)["player"], "unknown")
        invalid = readings(frames, number=0, shoe=.99)
        self.assertEqual(landing.check(frames, None, POINT, "near", NET, False,
                                       readings=invalid)["player"], "unknown")

    def test_nearby_or_ambiguous_boxes_cannot_exclude_51(self):
        frames = pose_window(label=0)
        rows = readings(frames)
        rows[20] *= 2
        for obs in (rows, readings(frames, (448, 235, 590, 470)),
                    readings(frames, (140, 50, 210, 246)), readings(frames, number=2)):
            self.assertEqual(at_net(frames, readings=obs)["player"], "unknown")
        with self.assertRaises(ValueError):
            at_net(frames, readings=rows[:-1][:20])

    def test_approach_needs_a_hand_and_both_ends(self):
        frames = pose_window(direct=True)
        high = dict(POINT, y=289)
        rows = readings(frames, (450, 241, 594, 476))

        def fit():
            return landing.approach(frames, None, high, "near", NET, True, rows)

        self.assertEqual(fit()["player"], "51")
        for f in frames:
            for j in f["people"][0]["joints"][4:6]:
                j[2] = .01
        self.assertIsNone(fit())
        frames = pose_window(direct=True)
        rows = rows[:21]+[[] for _ in rows[21:]]
        self.assertIsNone(fit())

    def test_preserve_prior_and_abstain_on_disagreement(self):
        self.assertEqual(landing.review_player("51", False, "unknown"), "unknown")
        self.assertEqual(landing.review_player("51", False, "57"), "57")
        self.assertEqual(landing.review_player("51", True, "other"), "unknown")
        self.assertEqual(landing.review_player("51", True, "unknown"), "51")
        self.assertEqual(landing.review_player("other", False, "57"), "57")

    def test_reverse_path_retains_source_clock_and_only_supplements_an_attack(self):
        frames = pose_window(direct=True)
        for f in frames:
            if f["t"] >= 10:
                f["direct"] = []
                f["people"][0]["clipped"] = True
        copy = deepcopy(frames)

        def result(attack, original="unknown"):
            return landing.assess(frames, None, POINT, "near", NET, True,
                                  [[] for _ in frames], None, attack, original, False)

        self.assertEqual(result(False)["review_player"], "unknown")
        self.assertNotIn("before_jump", result(True, "57"))
        confirmed = result(True)
        self.assertEqual(confirmed["player"], "unknown")
        self.assertEqual(confirmed["review_player"], "51")
        evidence = confirmed["before_jump"]
        self.assertLess(evidence["first_s"], evidence["time_s"])
        self.assertGreater(evidence["before"]["number51"], 0)
        self.assertEqual(copy, frames)
        for f in frames:
            if 9.6 < f["t"] < 9.9:
                f["people"] = []
        self.assertEqual(result(True)["review_player"], "unknown")


class Integration(unittest.TestCase):
    item = dict(BASE, set=1, rally="r1", start=8, end=13, time_s=10)

    def test_offline_integrity(self):
        with tempfile.TemporaryDirectory() as root:
            detector = type("Detector", (), dict(folder=Path(root), cached_only=True))
            limbs = type("Observations", (), dict(version="v", detector=detector, models=(None, None, None, None)))
            court = CourtReadings(limbs)
            frames = pose_window()

            def scan():
                return court.scan(None, "lock", self.item, POINT, frames)

            with self.assertRaisesRegex(ValueError, "missing landing"):
                scan()
            detector.cached_only = False
            with patch("landing_frames.observe", return_value=readings(frames)):
                self.assertEqual(scan(), readings(frames))
            detector.cached_only = True
            self.assertEqual(scan(), readings(frames))
            packet, = detector.folder.glob("*.json")
            self.assertIn("lock", read(packet))
            packet.write_text('{"lock":"bad","values":[]}')
            with self.assertRaisesRegex(ValueError, "changed landing"):
                scan()

    def test_missing_or_shifted_clock(self):
        frames = pose_window()
        with patch("landing_frames.batches", return_value=[]):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                observe(None, (9.18, 10.86), frames, None)
        with patch("landing_frames.batches", return_value=[[None]]):
            with self.assertRaisesRegex(ValueError, "misaligned"):
                observe(None, (9.22, 10.86), frames, None)

    def test_follow_up_sheet_keeps_the_row_index_and_marks_uncertainty(self):
        cv, np = MagicMock(), MagicMock()
        frame = MagicMock()
        cv.imencode.return_value = (True, MagicMock(tobytes=lambda: b"sheet"))
        sequence = {}
        for i, key in enumerate(("second", "third"), 1):
            owner = dict(point=dict(POINT, time_s=10+i), part=None, player="unknown")
            sequence[key] = dict(owner=owner, landing=dict(review_player="57" if i == 2 else "unknown"))
        evidence = dict(first=POINT, possible_swings=[], possible_sequences=[])
        with tempfile.TemporaryDirectory() as root, patch.dict(sys.modules, {"cv2": cv, "numpy": np}), \
                patch("night_swing.batches", return_value=[[frame]*125]):
            dest = Path(root)/"check.jpg"
            self.assertTrue(sheet(None, self.item, evidence, dest, continuation=sequence))
            self.assertEqual(dest.read_bytes(), b"sheet")
            labels = {c.args[1] for c in cv.putText.call_args_list}
            self.assertIn("57?", labels)
            self.assertIn("check player", labels)

    def test_landing_only_enriches_linked_continuations(self):
        profile = dict(sides={"1": "near"}, net=[0, 180, 640, 180], orange=True)
        with patch("night_swing.Detector") as detector, patch("night_swing.Detail") as zoom, \
                patch("night_swing.OwnerReview") as owner, patch("night_swing.LandingReview") as trial:
            detector.scan.return_value = path()
            zoom.scan.side_effect = lambda v, lock, x, p: detail(p)
            owner.review.return_value = owner.inspect.return_value = dict(player="unknown", part=None)
            args = (None, "lock", self.item, profile, detector, zoom)
            baseline = review(*args, owner=owner, team_owners=True)
            trial.inspect.return_value = dict(player="57", review_player="57")
            updated = review(*args, owner=owner, landing=trial)
            for row in updated["continuation"].values():
                self.assertEqual(row.pop("landing")["player"], "57")
            self.assertEqual(baseline, updated)
            self.assertEqual([c.args[-2] for c in trial.inspect.call_args_list], [False, True])
