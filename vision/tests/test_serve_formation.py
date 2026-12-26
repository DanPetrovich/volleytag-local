"""An omitted serve can be recovered without a single ball observation."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_rally_coverage import compare_cases
from formation_view import Layouts
from paired_review import read
from pause_review import checked, template
from rally_recall import playlist, sweep
from serve_formation import collective, live, pulses, starts, windows


GAP = dict(start=10., end=42., game=1, kind="between", check=False)


def activity():
    return [dict(t=i/10, motion=1900 if i < 245 else 5900)
            for i in range(150, 400)]


def court():
    return [[(x+shift, y, h) for y, h in ((133, 48), (240, 87)) for x in (185, 295, 430)]
            for shift in (0, 1, 2, 4, 22, 38)]


class Formation(unittest.TestCase):
    def test_onset_requires_no_ball_or_score(self):
        shots = []
        t, = starts(activity(), lambda x: shots.append(x) or court())
        self.assertAlmostEqual(t, 24.5, delta=.8)
        self.assertEqual(len(shots), 1)
        self.assertFalse(starts(activity(), lambda _: [court()[0]]*6))

    def test_one_side_benches_or_a_wandering_player_are_insufficient(self):
        for rows in ([r[:3] for r in court()], [r[3:] for r in court()],
                     [[(61, y, h) for x, y, h in r] for r in court()],
                     [[r[0]]+court()[0][1:] for r in court()]):
            self.assertFalse(collective(rows))
        for i in range(6):
            rows = court()
            rows[i] = []
            self.assertFalse(collective(rows))

    def test_cut_freeze_discontinuity_and_replay(self):
        frames = activity()
        for value in (0, 55000):
            self.assertFalse(pulses([dict(f, motion=value) if f["t"] == 24.5 else f for f in frames]))
        self.assertFalse(pulses([f for f in frames if f["t"] != 24.5]))
        self.assertFalse(pulses(frames[:30]))
        self.assertEqual(live([20, 34], [(22, 24)]), [34])
        self.assertEqual(live([20, 34], [(18, 19)]), [34])

    def test_merge_keeps_original_support_and_limits(self):
        clips = [dict(start=10., end=19., arcs=[dict(lo=12., hi=14.)], route="reserve"),
                 dict(start=26., end=41., arcs=[dict(lo=33., hi=34.)], route="rescued")]
        clip, = windows([21., 40.], GAP, clips)
        self.assertEqual((clip["start"], clip["end"]), (10, 42))
        self.assertEqual(clip["onsets"], [21., 40.])
        self.assertEqual(len(clip["arcs"]), 2)
        self.assertEqual(clips[0]["end"], 19.)
        self.assertNotIn("onsets", clips[0])
        self.assertEqual(windows([], GAP, clips), clips)

    def test_playback_and_review_require_evidence_and_context(self):
        rows = [dict(id="r1", start=42, end=45, set=1, before=[0, 0])]
        for banned in ([], [(24, 25)]):
            with patch("formation_view.Layouts") as detector, \
                    patch("broadcast_check.interruptions", return_value=[]), \
                    patch("rally_recall.samples", return_value=activity()), \
                    patch("rally_recall.airborne", return_value=[]), \
                    patch("rally_recall.exclusions", return_value=banned) as masks:
                detector.return_value.scan.return_value = court()
                g, = sweep(None, "lock", rows, 45, None, only=True, formation=True)
                self.assertTrue(g["unfiltered"])
                self.assertTrue(masks.call_args.args[-1])
                self.assertEqual(bool(g["clips"]), not banned)
                if banned:
                    continue
                clip, = playlist([], [g])["items"]
                self.assertEqual(clip["reason"], "formation")
                self.assertEqual(clip["focus"], g["clips"][0]["onsets"][0])
                protected = playlist([], [dict(g, check=True)])["items"][0]
                self.assertEqual(protected["reason"], "score")
                matches = [dict(video="video", items=[clip, protected])]
                packet = template(matches)
                card, = packet["cards"]
                card.update(decision="idle", context=True, note="Checked both sides")
                a, b = checked(matches, packet)[0]["items"]
                self.assertTrue(a["reviewed_idle"])
                self.assertEqual(b, protected)

    def test_no_credit_for_padding_or_duplicate_evidence(self):
        short = dict(start=22., end=25.)
        times = [23., 23.2, 23.4]
        report = compare_cases([(short, GAP, [], [], [21., 22.]),
                                (short, GAP, [], [], [24.]),
                                (short, GAP, [], times, [22.]),
                                (dict(short, end=38.), GAP, [], [], [22., 28., 36.]),
                                (short, None, [], [], []),
                                (None, GAP, [], [], [22., 23.]),
                                (None, GAP, [], times, [22.])], formation=True)
        self.assertEqual(report["with_reserve"]["full"], 1)
        self.assertEqual(report["formation"]["within_one_second"], 2)
        counts = report["combined"]
        self.assertEqual((counts["full"], counts["hidden"]), (2, 5))
        self.assertEqual((counts["lost_full"], counts["recovered_full"]), (0, 1))
        self.assertEqual((counts["missed_no_flight"], counts["recovered_no_flight"]), (4, 1))
        self.assertEqual((counts["alerts"], counts["extra_alerts"]), (2, 1))

    def test_motion_audit_exposes_rejected_layout_but_respects_masks(self):
        rows = [dict(id="r1", start=42, end=45, set=1, before=[0, 0])]
        with patch("formation_view.Layouts") as detector, \
                patch("broadcast_check.interruptions", return_value=[]), \
                patch("rally_recall.samples", return_value=activity()), \
                patch("rally_recall.airborne", return_value=[]), \
                patch("rally_recall.exclusions", return_value=[]) as masks:
            detector.return_value.scan.return_value = [[]]*6
            self.assertFalse(sweep(None, "lock", rows, 45, None, formation=True))
            gap, = sweep(None, "lock", rows, 45, None, motion_audit=True)
            clip, = playlist([], [gap])["items"]
            self.assertEqual(clip["reason"], "motion")
            self.assertEqual(clip["focus"], starts(activity())[0])
            masks.return_value = [(23, 24)]
            gap, = sweep(None, "lock", rows, 45, None, motion_audit=True)
            self.assertFalse(gap["clips"])

    def test_mixed_window_retains_both_signals_and_highlights_uncertainty(self):
        c, = windows([21., 27.], GAP, [], verified=[21.])
        self.assertEqual(c["onsets"], [21., 27.])
        self.assertEqual(c["unverified"], [27.])
        clip, = playlist([], [dict(GAP, clips=[c], interruptions=[])])["items"]
        self.assertEqual((clip["start"], clip["focus"], clip["end"]), (18., 27., 33.))

    def test_whole_gap_protection_needs_no_player_inference(self):
        rows = [dict(id="r1", start=42, end=45, set=1, before=[1, 0])]
        with patch("formation_view.Layouts") as detector, \
                patch("rally_recall.samples", return_value=activity()), \
                patch("rally_recall.airborne", return_value=[]):
            gap, = sweep(None, "lock", rows, 45, None, formation=True)
            detector.return_value.scan.assert_not_called()
            clip, = playlist([], [gap])["items"]
            self.assertEqual((clip["reason"], clip["start"], clip["end"]), ("score", 0, 42))

    def test_cached_only_never_loads_weights_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as tmp, patch("formation_view.digest", return_value="v"), \
                patch("formation_view.load_ball_model") as load, \
                patch("formation_view.extract", return_value=[[]]*6):
            folder = Path(tmp)
            cached = Layouts(folder, True)
            with self.assertRaisesRegex(ValueError, "missing"):
                cached.scan(None, "a", 9)
            load.assert_not_called()
            self.assertEqual(Layouts(folder).scan(None, "a", 9), cached.scan(None, "a", 9))
            load.assert_called_once()
            with self.assertRaisesRegex(ValueError, "missing"):
                cached.scan(None, "b", 9)
            path, = folder.iterdir()
            packet = read(path)
            path.write_text('{"lock":"'+packet["lock"]+'","rows":[]}')
            with self.assertRaisesRegex(ValueError, "changed"):
                cached.scan(None, "a", 9)


if __name__ == "__main__":
    unittest.main()
