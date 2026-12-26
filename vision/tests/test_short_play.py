"""Short serves and dead balls must remain available, including failed visual checks."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_rally_coverage import compare_cases
from night_recall import render
from paired_review import read
from pause_review import checked, template
from rally_recall import playlist, sweep
from short_play import short_proposals


GAP = dict(kind="between", game=1, start=10., end=43., check=False)
TIMES = [23., 23.2, 23.4]


def activity(before=4000, after=4100):
    return [dict(t=i/10, motion=before if i < 230 else after) for i in range(150, 414)]


class ShortPlay(unittest.TestCase):
    def test_return_is_just_a_hint(self):
        clip, = short_proposals(TIMES, GAP, activity())
        self.assertEqual(clip["route"], "reserve")
        decision, = playlist([], [dict(GAP, clips=[clip], interruptions=[])])["items"]
        self.assertEqual(decision["reason"], "return")
        self.assertNotIn("reviewed_idle", decision)
        self.assertEqual((decision["start"], decision["end"]), (17, 29.4))

    def test_keep_quiet_formation_sudden_response_dense_flight_and_missing_context(self):
        for times, frames, reason in [
            (TIMES, activity(1500, 1700), "reaction"),
            (TIMES, activity(3100, 6400), "reaction"),
            ([23+i/10 for i in range(18)], activity(), "sustained"),
            (TIMES, [], "uncertain"),
            (TIMES, [r for r in activity() if r["t"] != 23.1], "uncertain"),
        ]:
            c, = short_proposals(times, GAP, frames)
            self.assertEqual(c["route"], reason)

    def test_single_weak_observation_needs_motion_and_room_on_both_sides(self):
        self.assertFalse(short_proposals([23], GAP, activity()))
        self.assertFalse(short_proposals([23], GAP, activity(3000, 3900)))
        self.assertFalse(short_proposals([23], GAP, activity(0, 8000)))
        self.assertFalse(short_proposals([23], dict(GAP, end=26), activity(2000, 6100)))
        self.assertFalse(short_proposals([23], GAP, activity(2000, 6100)[:81]))
        self.assertFalse(short_proposals([], GAP, activity(2000, 6100)))
        c, = short_proposals([23], GAP, activity(2000, 6100))
        self.assertEqual((c["start"], c["end"], c["route"]), (17, 29, "rescued"))

    def test_overlap_with_rescue_never_truncates(self):
        times = [16.9, 17.1, 17.3, 23, 23.1, 32, 32.2, 32.4]
        c, = short_proposals(times, GAP, activity(3000, 7100))
        self.assertLessEqual(c["start"], 11)
        self.assertGreaterEqual(c["end"], 38.4)
        self.assertEqual(c["route"], "rescued")

    def test_replay_mask_applied_to_lone_flight_before_review(self):
        rows = [dict(id="r1", start=43, end=46, set=1, before=[0, 0])]
        with patch("rally_recall.samples", return_value=activity(2000, 6100)), \
                patch("broadcast_check.interruptions", return_value=[]), \
                patch("rally_recall.airborne", side_effect=[[23], []]), \
                patch("rally_recall.exclusions", return_value=[(22, 24)]) as masks:
            result, = sweep(None, "lock", rows, 46, None, only=True, short_play=True)
            self.assertTrue(result["unfiltered"])
            self.assertFalse(result["clips"])
            self.assertTrue(masks.call_args.args[-1])

    def test_one_gain_cannot_hide_one_loss(self):
        h = dict(start=22.5, end=24)
        report = compare_cases([(h, GAP, activity(), TIMES),
                                (h, GAP, activity(1800, 6500), [23]),
                                (None, GAP, activity(), TIMES)], True)
        self.assertEqual(report["extended"]["full"], 1)
        self.assertEqual(report["main"]["full"], 1)
        self.assertEqual(report["main"]["lost_full"], 1)
        self.assertEqual(report["main"]["recovered_full"], 1)
        self.assertEqual(report["with_reserve"]["full"], 2)
        self.assertEqual(report["main"]["alerts"], 0)
        self.assertEqual(report["with_reserve"]["alerts"], 1)


class ContextReview(unittest.TestCase):
    def setUp(self):
        items = [dict(reason=reason, start=i*10, end=i*10+8)
                 for i, reason in enumerate(("flight", "return", "reaction", "score", "interrupted"))]
        items.append(dict(reason="kept", id="r1", start=50, end=54))
        self.matches = [dict(title="A", video="local", video_sha256="hash", items=items)]
        self.packet = template(self.matches)

    def test_no_default_hiding_and_immutable_protected_intervals(self):
        self.assertEqual(checked(self.matches, self.packet), self.matches)
        self.assertEqual(len(self.packet["cards"]), 3)
        before = deepcopy(self.matches)
        self.packet["cards"][0].update(decision="idle", context=True, note="Teams walking")
        self.packet["cards"][1].update(decision="play", context=True)
        items = checked(self.matches, self.packet)[0]["items"]
        self.assertEqual(self.matches, before)
        self.assertTrue(items[0]["reviewed_idle"])
        self.assertEqual(items[1:], self.matches[0]["items"][1:])

    def test_reject_unsafe_and_mismatched_review(self):
        for changes in (dict(decision="idle"), dict(decision="idle", context=True),
                        dict(decision="idle", note="Waiting"), dict(start=5),
                        dict(decision="maybe"), dict(context=1), dict(extra=True)):
            p = deepcopy(self.packet)
            p["cards"][0].update(changes)
            with self.assertRaises(ValueError):
                checked(self.matches, p)
        self.packet["cards"].reverse()
        with self.assertRaises(ValueError):
            checked(self.matches, self.packet)
        self.packet = template(self.matches)
        self.matches[0]["video_sha256"] = "changed"
        with self.assertRaises(ValueError):
            checked(self.matches, self.packet)

    def test_output_is_read_only_and_note_is_escaped(self):
        self.packet["cards"][1].update(decision="idle", context=True, note="</script>")
        with tempfile.TemporaryDirectory() as tmp, patch("night_recall.local"):
            dest = Path(tmp)/"page"
            render(dest, self.matches, short_play=True, review=self.packet)
            self.assertEqual(read(dest/"pause-review.json"), self.packet)
            self.assertIn(r"\u003c/script>", (dest/"index.html").read_text())
            self.assertTrue(read(dest/"report.json")["matches"][0]["items"][1]["reviewed_idle"])
            with self.assertRaises(FileExistsError):
                render(dest, self.matches, short_play=True, review=self.packet)


if __name__ == "__main__":
    unittest.main()
