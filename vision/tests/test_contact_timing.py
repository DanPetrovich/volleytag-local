import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_exact_contact_metadata
from contact_timing import QUEUE, cue_errors, from_cache, matches, propose, report, review_items

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


class TimingTest(unittest.TestCase):
    def setUp(self):
        self.clip = dict(video="match.mp4", start_s=90, end_s=390,
                         proposals=dict(ball=[100., 110.], uniform=[94., 94.5]))
        self.events = [
            dict(timestamp=103.5, set=1, id="a", action="attack"),
            dict(timestamp=110.5, set=1, id="b", action="serve"),
        ]

    def items(self):
        return review_items(0, self.clip, dict(player=51, events=self.events), 50)

    def test_one_to_one_inclusive(self):
        self.assertEqual(matches([6, 8], [7], 2), 1)
        self.assertEqual(matches([8, 6], [7, 4], 2), 2)
        self.assertEqual(matches([6], [3.9999], 2), 0)

    def test_peaks_spaced_equal_control_budget(self):
        windows = [dict(start_s=1, end_s=12)]
        scores = {0: 1, 1: .6, 2: .6, 4: .5, 6: .2, 9: .4, 12: 0}
        self.assertEqual(propose(scores, windows, 24), dict(ball=[1, 4], uniform=[2, 9]))
        self.assertEqual(propose({1: 0}, windows, 24), dict(ball=[], uniform=[]))

    def test_filter_and_preserve_ids(self):
        self.events += [dict(self.events[0], set=3), dict(self.events[0], player=2),
                        dict(self.events[0], timestamp=390),
                        dict(self.events[0], timestamp=90, id="c")]
        items = self.items()
        self.assertEqual([x["event_id"] for x in items], ["c", "a", "b"])
        self.assertEqual(items[0]["window_start_s"], 90)
        self.assertEqual(items[1]["window_start_s"], 96.5)
        self.assertEqual(items[1]["fps"], 50)
        self.events.append(dict(self.events[0]))
        with self.assertRaises(ValueError):
            self.items()

    def test_no_invented_times_for_offscreen(self):
        queue = dict(kind=QUEUE, clips=[self.clip], items=self.items())
        first, second = [x["id"] for x in queue["items"]]
        answers = {first: dict(item_id=first, decision="contact", exact_contact_time_s=100),
                   second: dict(item_id=second, decision="offscreen_contact")}
        row, = report(queue, answers)
        self.assertEqual(row["visible"]["total"], 1)
        self.assertEqual(row["visible"]["ball_plus_0s"]["within_1s"], 1)
        self.assertNotIn("ball_plus_2s", row["visible"])
        self.assertEqual(row["logged"]["ball_plus_2s"]["within_2s"], 2)
        self.assertEqual(row["median_log_delay_s"], 3.5)
        answers[first]["exact_contact_time_s"] = 0
        with self.assertRaises(ValueError):
            report(queue, answers)
        del answers[first]
        with self.assertRaisesRegex(ValueError, "one answer"):
            report(queue, answers)

    def test_only_manual_rows_get_an_optional_preview(self):
        events = [dict(self.events[0], source="manual"),
                  dict(self.events[1], source="voice"),
                  dict(self.events[0], id="c", timestamp=113),
                  dict(self.events[0], id="d", timestamp=91, source="manual")]
        data = dict(player=51, events=events)
        default = review_items(0, self.clip, data, 50)
        self.assertTrue(all("review_cue_s" not in r for r in default))
        items = review_items(0, self.clip, data, 50, manual_delay_s=2)
        self.assertEqual([x.get("review_cue_s") for x in items], [None, 101.5, None, None])
        self.assertEqual(items[1]["approx_time_s"], 103.5)
        self.assertEqual(items[1]["window_start_s"], 96.5)
        self.assertEqual(items[2]["input_source"], "voice")
        for delay in (-1, 0, 7, float("nan")):
            with self.assertRaises(ValueError):
                review_items(0, self.clip, data, 50, manual_delay_s=delay)

    def test_confirmed_without_time_is_neither_a_negative_nor_a_timed_contact(self):
        items = self.items()
        queue = dict(kind=QUEUE, clips=[self.clip], items=items)
        first, second = [x["id"] for x in items]
        answers = {first: dict(item_id=first, decision="contact_no_frame", exact_contact_time_s=None),
                   second: dict(item_id=second, decision="uncertain", exact_contact_time_s=None)}
        row, = report(queue, answers)
        self.assertEqual(row["decisions"], {"contact_no_frame": 1, "uncertain": 1})
        self.assertEqual(row["visible"]["total"], 0)
        self.assertIsNone(row["median_log_delay_s"])
        items[0]["input_source"] = "visual_check"
        row, = report(queue, answers)
        self.assertEqual(row["visual_checks"]["decisions"], {"contact_no_frame": 1})
        self.assertEqual(row["visual_checks"]["visible"]["total"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            src, result, dst = [Path(tmp) / s for s in ("q.json", "r.json", "m.json")]
            src.write_text(json.dumps(queue))
            result.write_text(json.dumps(dict(answers=answers)))
            with patch.object(sys, "argv", ["build", str(src), str(result), "--output", str(dst)]), \
                    contextlib.redirect_stdout(io.StringIO()):
                build_exact_contact_metadata.main()
            payload = json.loads(dst.read_text())
            self.assertEqual(payload["samples"], [])
            self.assertEqual(payload["counts"]["omitted_contact_no_frame"], 1)
            self.assertEqual(payload["counts"]["omitted_offscreen_or_uncertain"], 1)
        for decision, t in (("contact_no_frame", 100), ("contact", None), ("unknown", None)):
            answers[first].update(decision=decision, exact_contact_time_s=t)
            with self.assertRaises(ValueError):
                report(queue, answers)

    def test_cue_is_scored_against_its_own_visible_event_only(self):
        events = [dict(r, source="manual") for r in self.events]
        items = review_items(0, self.clip, dict(player=51, events=events), 50, 2)
        queue = dict(kind=QUEUE, clips=[self.clip], items=items)
        first, second = [x["id"] for x in items]
        answers = {first: dict(item_id=first, decision="contact", exact_contact_time_s=101.75),
                   second: dict(item_id=second, decision="offscreen_contact")}
        row, = report(queue, answers)
        self.assertEqual(row["manual_review_cue"], cue_errors([.25]))
        self.assertEqual(row["manual_review_cue"]["within_250ms"], 1)
        self.assertEqual(row["manual_review_cue"]["total"], 1)
        self.assertEqual(row["median_log_delay_s"], 1.75)
        self.assertIsNone(cue_errors([])["median_abs_error_s"])

    def test_visual_checks_do_not_change_logged_metrics_or_delay(self):
        items = self.items()
        items[1]["input_source"] = "visual_check"
        answers = {r["id"]: dict(item_id=r["id"], decision="contact", exact_contact_time_s=t)
                   for r, t in zip(items, [100., 110.])}
        row, = report(dict(kind=QUEUE, clips=[self.clip], items=items), answers)
        self.assertEqual(row["logged"]["total"], 1)
        self.assertEqual(row["visible"]["total"], 1)
        self.assertEqual(row["visual_checks"]["decisions"], {"contact": 1})
        self.assertEqual(row["visual_checks"]["visible"]["ball_plus_0s"]["within_0.25s"], 1)
        self.assertEqual(row["median_log_delay_s"], 3.5)

    @unittest.skipIf(np is None, "requires NumPy")
    def test_shared_half_seconds_and_video_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "clip.npz"
            meta = dict(kind="volleytag.rally-assist.v1", video="a.mp4", start_s=0,
                        end_s=30, windows=[dict(start_s=0, end_s=30)], candidates=[])
            times = np.arange(3., 19.)
            x = np.zeros((len(times), 89), dtype="f4")
            x[0, 55] = x[1, 47] = .8
            np.savez(cache, video="a.mp4", start_s=0, end_s=20, times=times, features=x)
            self.assertEqual(from_cache(cache, meta)["proposals"]["ball"], [3.5])
            with self.assertRaises(ValueError):
                from_cache(cache, dict(meta, video="other.mp4"))
            x[1, 47] = .3
            np.savez(cache, video="a.mp4", start_s=0, end_s=20, times=times, features=x)
            with self.assertRaisesRegex(ValueError, "conflicting"):
                from_cache(cache, meta)

    @unittest.skipIf(np is None, "requires NumPy")
    def test_requires_full_extractor_grid_even_for_fractional_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "clip.npz"
            meta = dict(kind="volleytag.rally-assist.v1", video="a.mp4", start_s=0,
                        end_s=30, windows=[dict(start_s=0, end_s=30)], candidates=[])
            times = 2.25 + 3 + np.arange(16)

            def read(grid):
                np.savez(cache, video="a.mp4", start_s=2.25, end_s=22.75, times=grid,
                         features=np.zeros((len(grid), 89), dtype="f4"))
                return from_cache(cache, meta)

            self.assertEqual(read(times)["proposals"]["ball"], [])
            for grid in (times[1:], times[:-1], np.delete(times, 4), times + .5, times - 1):
                with self.subTest(grid=grid), self.assertRaisesRegex(ValueError, "time grid"):
                    read(grid)


if __name__ == "__main__":
    unittest.main()
