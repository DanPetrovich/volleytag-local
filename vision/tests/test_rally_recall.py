"""An extra playback list must never silently become a personal highlight or a cut."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import night_recall
import rally_recall as recall


def row(**overrides):
    data = dict(id="r1", decision="review", reason="uncertain", set=1, start=10., end=15.,
                before=[0, 0], after=[1, 0], readings=[
                    dict(name="ИИ 1", times=[11.5]),
                    dict(name="По игроку · да", verdict="yes", times=[11.]),
                    dict(name="По мячу · неясно", verdict="unsure", times=[])])
    return dict(data, **overrides)


class Touch(unittest.TestCase):
    def test_clock_agreement_and_abstention(self):
        r = row()
        self.assertEqual(recall.aligned_touch(r), 11)
        r["readings"][0]["times"] = [11.51]
        self.assertIsNone(recall.aligned_touch(r))
        r["readings"].append(dict(name="Журнал", times=[11.]))
        self.assertIsNone(recall.aligned_touch(r))
        r["readings"][0]["times"] = [11.]
        r["readings"][-2]["verdict"] = "no"
        self.assertIsNone(recall.aligned_touch(r))

    def test_only_full_unresolved_rows(self):
        for attrs in [dict(partial=True), dict(gap={"start": 2}), dict(decision="skip"),
                      dict(decision="keep"), dict(reason="empty"), dict(start=11.2)]:
            self.assertIsNone(recall.aligned_touch(row(**attrs)))

    def test_boundary_agreement_requires_two_distinct_primary_reads(self):
        r = row(reason="boundary", readings=[dict(name="ИИ 1", times=[13., 13.1])])
        self.assertIsNone(recall.aligned_touch(r))
        r["readings"].append(dict(name="ИИ 2", times=[13.2]))
        self.assertEqual(recall.aligned_touch(r), 13)
        r["readings"].append(r["readings"][0])
        with self.assertRaises(ValueError):
            recall.aligned_touch(r)

    def test_additive_playlist_does_not_change_queue(self):
        rows = [row(), row(id="r2", start=20, end=24, decision="keep"),
                row(id="r3", start=31, end=38, decision="skip")]
        orig = deepcopy(rows)
        report = recall.playlist(rows, [])
        self.assertEqual([r["id"] for r in report["items"]], ["r1", "r2"])
        self.assertEqual(report["extras"], [dict(id="r1", time=11)])
        self.assertEqual(rows, orig)
        self.assertEqual(rows[0]["decision"], "review")


class Pauses(unittest.TestCase):
    def test_set_breaks_do_not_cross_or_duplicate_play(self):
        a, b = row(), row(start=70, end=90, set=2, before=[1, 0])
        intervals = list(recall.spaces([a, b], 100))
        self.assertEqual([(i["start"], i["end"]) for i in intervals],
                         [(0, 10), (15, 25), (25, 70), (90, 100)])
        self.assertEqual([i["check"] for i in intervals], [False, False, True, False])
        self.assertTrue(list(recall.spaces([a, dict(b, set=1, before=[3, 0])], 100))[1]["check"])

    def test_flight_clusters_in_a_pause_with_no_score_jump(self):
        gap = dict(start=20, end=55, kind="between", game=1, check=False)
        times = [25.1, 25.2, 25.3, 25.4, 27.1, 27.2, 27.3, 27.4]
        self.assertFalse(recall.proposals(times[:-1], gap))
        clip, = recall.proposals(times, gap)
        self.assertEqual((clip["start"], clip["end"]), (20.1, 32.4))
        self.assertFalse(recall.proposals([t-4 for t in times], gap))
        self.assertFalse(recall.proposals([t+28 for t in times], gap))
        item, = recall.playlist([], [dict(gap, clips=[clip], interruptions=[])])["items"]
        self.assertEqual(item["reason"], "flight")
        self.assertNotIn("id", item)

    def test_discontinuity_keeps_entire_gap_without_visible_ball(self):
        gap = dict(start=15, end=44, game=1, check=False, clips=[])
        for score, alarms in ((True, []), (False, [dict(kind="still")])):
            item, = recall.playlist([], [dict(gap, check=score, interruptions=alarms)])["items"]
            self.assertEqual((item["start"], item["end"]), (15, 44))
            self.assertIsNone(item["focus"])
            self.assertNotIn("side", item)

    def test_replay_not_promoted_and_raw_observation_retained(self):
        with patch("rally_recall.samples", return_value=[dict(t=1, motion=100)]), \
                patch("broadcast_check.interruptions", return_value=[]), \
                patch("rally_recall.airborne", side_effect=[[1+n/10 for n in range(10)], []]), \
                patch("rally_recall.exclusions", return_value=[(0, 4)]) as masks:
            gap, = recall.sweep(None, "lock", [row()], 15, None, only=True)
            self.assertTrue(masks.call_args.args[-1])
            self.assertTrue(gap["unfiltered"])
            self.assertFalse(gap["clips"])
            self.assertFalse(recall.playlist([], [gap])["items"])

    def test_read_only_html_has_no_log_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp, patch("night_recall.local", return_value="sample.mp4"):
            dest = Path(tmp)/"page"
            r = row()
            r["journal"] = "private comparison note"
            data = night_recall.pack("</script>", None, "video", dict(lock="source", rows=[r]), [])
            night_recall.render(dest, [data])
            html = (dest/"index.html").read_text()
            self.assertIn(r"\u003c/script>", html)
            self.assertNotIn(r["journal"], html)
            self.assertNotIn("private comparison note", (dest/"report.json").read_text())
            with self.assertRaises(FileExistsError):
                night_recall.render(dest, [data])
            with self.assertRaises(ValueError):
                night_recall.render(dest, [data, data])

    def test_missing_touch_checks_never_start_a_reader(self):
        with tempfile.TemporaryDirectory() as tmp, patch("night_recall.read", return_value={}), \
                patch("night_touch.read_images") as reader:
            with self.assertRaisesRegex(ValueError, "incomplete touch cache"):
                night_recall.replay(Path(tmp), dict(rows=[row()], lock="source"), None)
            reader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
