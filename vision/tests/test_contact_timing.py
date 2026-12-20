import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contact_timing import QUEUE, from_cache, matches, propose, report, review_items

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

    @unittest.skipIf(np is None, "requires NumPy")
    def test_shared_half_seconds_and_video_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "clip.npz"
            meta = dict(kind="volleytag.rally-assist.v1", video="a.mp4", start_s=0,
                        end_s=30, windows=[dict(start_s=0, end_s=30)], candidates=[])
            x = np.zeros((2, 89), dtype="f4")
            x[0, 55] = x[1, 47] = .8
            np.savez(cache, video="a.mp4", start_s=0, end_s=20, times=[3, 4], features=x)
            self.assertEqual(from_cache(cache, meta)["proposals"]["ball"], [3.5])
            with self.assertRaises(ValueError):
                from_cache(cache, dict(meta, video="other.mp4"))
            x[1, 47] = .3
            np.savez(cache, video="a.mp4", start_s=0, end_s=20, times=[3, 4], features=x)
            with self.assertRaisesRegex(ValueError, "conflicting"):
                from_cache(cache, meta)


if __name__ == "__main__":
    unittest.main()
