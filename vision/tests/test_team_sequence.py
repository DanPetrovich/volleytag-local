"""Synthetic passing sequences and the opt-in cache contract. No models or recordings needed."""

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import night_reception as night
import team_sequence as seq
from paired_review import encode, read
from test_first_receiver import FLIGHT, HIT, ROW, TRACK, person

EARLY = dict(time_s=1.1, x=220., y=220., size=14.)
LATER = dict(HIT, size=14.)
PROFILE = dict(net=[90, 100, 550, 100], sides={"1": "near"}, orange=True)
NET = [180, 200, 1100, 200]
UNKNOWN = dict(receiver="unknown", reserve=False, reason="pose_gap")


def rally(rise=115., omit=lambda i, y: False):
    samples = []
    for i in range(-7, 33):
        f = i/25
        if i < 0:
            x, y = 220-7*i, 220+15*i
        elif i <= 25:
            x, y = 220+180*f, 220-4*rise*f*(1-f)
        else:
            x, y = 400-6*(i-25), 220-14*(i-25)
        samples.append([round(1.1+f, 6), [] if omit(i, y) else [[x, y, .94, 14.]]])
    return samples


def view(c):
    return [dict(t=c["time_s"]+.04*i, people=[person(c["x"], (c["x"], c["y"]))])
            for i in range(-4, 5)]


def track(x=400):
    return dict(width=1280, height=720, samples=[
        dict(t=t, box=[x-20, 185, x+20, 285], supported=True) for t in (.86, 1.10, 1.34, 1.58, 1.82, 2.06)])


class TeamSequenceTest(unittest.TestCase):
    def analyze(self, *, hit=LATER, samples=None, player=None, side="near", adjacent=view):
        return seq.analyze(rally() if samples is None else samples, dict(start=.30, end=3.), hit,
                           view(hit), track() if player is None else player, 0., side, NET, adjacent)

    def test_same_flight_distinguishes_first_and_second_touch(self):
        first, second = self.analyze(hit=EARLY), self.analyze()
        self.assertEqual(first["reason"], "first_of_pair")
        self.assertEqual(second["reason"], "second_touch")
        self.assertEqual(first["flight"], second["flight"])
        self.assertGreaterEqual(second["flight"]["frames"], 20)
        self.assertIs(seq.route(UNKNOWN, first), UNKNOWN)
        result = seq.route(UNKNOWN, second)
        self.assertTrue(result["reserve"])
        self.assertEqual(result["box"], second["passer"])
        self.assertAlmostEqual(result["time_s"], EARLY["time_s"], delta=.04)

    def test_earlier_reception_by_target_or_lost_track_keeps_card(self):
        for player in (track(220), track(275), dict(TRACK, samples=[]), TRACK):
            evidence = self.analyze(player=player)
            self.assertEqual(evidence["reason"], "possible_target_first")
            self.assertIs(seq.route(UNKNOWN, evidence), UNKNOWN)

    def test_does_not_override_an_existing_receiver(self):
        evidence = self.analyze()
        for receiver in ("target", "other", "away"):
            prior = dict(receiver=receiver, reserve=receiver != "target")
            self.assertIs(seq.route(prior, evidence), prior)

    def test_break_in_flight_or_static_distractor_is_not_a_pass(self):
        for gap in (lambda i, y: 7 <= i <= 17, lambda i, y: i < 7 or i > 18):
            samples = rally(omit=gap)
            for _, balls in samples:
                balls.append([220, 210, .99, 14.])
            self.assertIsNone(seq.arc(samples, EARLY, LATER))
            self.assertFalse(seq.route(UNKNOWN, self.analyze(samples=samples))["reserve"])

    def test_above_frame_apex_requires_exit_and_return(self):
        # A longer flight has time to rise out of view.
        samples = rally(270, omit=lambda i, y: y < 0)
        for row in samples:
            row[0] = 1.1+(row[0]-1.1)*1.5
        end = dict(LATER, time_s=2.6)
        evidence = seq.arc(samples, EARLY, end)
        self.assertGreater(evidence["outside"], 0)
        self.assertIsNone(seq.arc(samples[:19], EARLY, end))

    def test_partial_occlusion_at_passer_keeps_order(self):
        samples = rally(omit=lambda i, y: i == 0)
        evidence = self.analyze(samples=samples)
        self.assertEqual(evidence["reason"], "second_touch")
        self.assertAlmostEqual(evidence["first"]["time_s"], EARLY["time_s"], delta=.04)

    def test_missing_second_actor_and_wrong_clock(self):
        self.assertEqual(self.analyze(hit=EARLY, adjacent=lambda c: [])["reason"], "uncertain_second")
        self.assertFalse(seq.separated(track(), 4., EARLY, person(220, (220, 220))["box"]))
        self.assertEqual(self.analyze(hit=dict(LATER, x=720.))["reason"], "no_link")
        self.assertEqual(self.analyze(hit=dict(LATER, time_s=1.6))["reason"], "no_link")

    def test_first_touch_overlaps_tracked_player_even_with_other_passer_box(self):
        # A cropped torso away from the contact is insufficient to disprove an outstretched hand.
        self.assertFalse(seq.separated(track(288), 0., EARLY, [182, 185, 222, 285]))
        weak = track()
        for sample in weak["samples"]:
            sample.update(supported=False)
        self.assertEqual(self.analyze(player=weak)["reason"], "possible_target_first")

    def test_no_negative_from_overhead_alone_or_wrong_side(self):
        samples = [[t, [[*ball, 14.] for ball in balls]] for t, balls in FLIGHT]
        self.assertEqual(self.analyze(samples=samples)["reason"], "no_link")
        self.assertEqual(self.analyze(side="far")["reason"], "uncertain_second")
        self.assertEqual(self.analyze(adjacent=lambda c: view(c)[:1])["reason"], "uncertain_first")
        self.assertEqual(self.analyze(adjacent=lambda c: view(LATER))["reason"], "uncertain_first")

    def test_ambiguous_link_or_contact_after_rally_keeps_review(self):
        match = (EARLY, LATER, dict(frames=12, total=13), False)
        with patch.object(seq, "pairs", return_value=[match, match]):
            self.assertEqual(self.analyze()["reason"], "ambiguous_link")
        with patch.object(seq, "pairs", return_value=[(EARLY, dict(LATER, time_s=3.1), {}, False)]):
            self.assertEqual(self.analyze()["reason"], "uncertain_flight")

    def test_scan_reuses_patches_and_guards_wide_samples(self):
        reader = SimpleNamespace(fps=25., offset=0., capture=None)
        before = deepcopy((ROW, PROFILE, FLIGHT))
        with TemporaryDirectory() as tmp, patch.object(night, "WEIGHTS", Path(__file__)), \
                patch.object(night.receiver_pose, "WEIGHTS", Path(__file__)), \
                patch.object(night, "observe", return_value=FLIGHT) as scan, patch.object(night, "load_ball_model"), \
                patch.object(night.receiver_pose, "load_pose"), patch.object(night, "attribute", return_value=UNKNOWN), \
                patch.object(night.receiver_pose, "observe_arms", side_effect=lambda c, f, o, h, tr, m: view(h)) as arms, \
                patch.object(night.sequence_video, "observe", return_value=rally()) as wide:
            args = (reader, [dict(ROW, start=.30)], {"r1": track()}, Path(tmp), "video")
            legacy = night.scan(*args, first_receiver=True)
            self.assertNotIn("sequence_rules", legacy)
            with self.assertRaisesRegex(ValueError, "missing team sequence"):
                night.scan(*args, team_profile=PROFILE, cached_only=True)
            wide.assert_not_called()
            result = night.scan(*args, team_profile=PROFILE)
            hit = result["rows"][0]["proposal"]
            self.assertEqual(hit["sequence"]["reason"], "second_touch")
            self.assertTrue(hit["attribution"]["reserve"])
            self.assertEqual(result, night.scan(*args, team_profile=PROFILE, cached_only=True))
            self.assertEqual(legacy, night.scan(*args, first_receiver=True, cached_only=True))
            other = night.scan(*args, team_profile=dict(PROFILE, sides={"1": "far"}), cached_only=True)
            self.assertNotEqual(result["sequence_rules"], other["sequence_rules"])
            self.assertFalse(other["rows"][0]["proposal"]["attribution"]["reserve"])
            scan.assert_called_once()
            wide.assert_called_once()
            self.assertEqual(arms.call_count, 2)
            self.assertEqual(before, (ROW, PROFILE, FLIGHT))
            path, = Path(tmp).glob("court-ball-*.json")
            path.write_text(encode(dict(read(path), samples=[])))
            with self.assertRaisesRegex(ValueError, "invalid team sequence"):
                night.scan(*args, team_profile=PROFILE, cached_only=True)


if __name__ == "__main__":
    unittest.main()
