import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from review_coverage import coverage, join_hints

try:
    import numpy as np
    from evaluate_long_context_rally_state import decode, source_context
    from rally_assist import aligned, loso, review_windows
    HAS_VISION = True
except ModuleNotFoundError as error:
    if error.name not in {"numpy", "sklearn"}:
        raise
    HAS_VISION = False


class PlaybackTest(unittest.TestCase):
    def setUp(self):
        self.clip = dict(kind="volleytag.rally-assist.v1", video="local.mp4", start_s=0, end_s=10,
                         windows=[dict(start_s=5, end_s=10)], candidates=[])
        self.adjacent = dict(self.clip, start_s=10, end_s=20, windows=[dict(start_s=10, end_s=12)])

    def test_adjacent_windows_and_half_open_timestamps(self):
        merged = join_hints([self.clip, self.adjacent])
        self.assertEqual(merged["windows"], [dict(start_s=5, end_s=12)])
        self.assertEqual(self.clip["windows"][0]["end_s"], 10)
        stats = coverage(merged, [dict(timestamp=t) for t in [2, 5, 10, 12, 20]])
        self.assertEqual((stats["marks"], stats["hits"], stats["normal_s"]), (4, 2, 7))
        self.assertAlmostEqual(stats["playback_estimate_s"], 12.2)

    def test_disallow_swapped_or_disjoint_video(self):
        for other in (dict(self.adjacent, start_s=11), dict(self.adjacent, video="b.mp4"), self.clip):
            with self.assertRaises(ValueError):
                join_hints([self.clip, other])

    def test_empty_hints_do_not_accelerate_all_video(self):
        stats = coverage(dict(self.clip, windows=[]), [])
        self.assertEqual(stats["normal_fraction"], 1.)
        self.assertIsNone(stats["mark_coverage"])


@unittest.skipUnless(HAS_VISION, "requires NumPy and sklearn")
class AssistTest(unittest.TestCase):
    def test_zero_mad_and_clip(self):
        values = np.zeros((100, 2))
        values[-1, 0] = 100
        x = source_context(np.arange(100), values, (1,))
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x[-1, 0], 5)
        self.assertTrue((x[:, 1] == 0).all())

    def test_window_bridge_and_smoothing_stop_at_replay(self):
        times = np.array([4., 5., 30., 31.])
        scores = np.array([0., 0., 1., 1.])
        x = source_context(times, scores[:, None], (8,))
        np.testing.assert_array_equal(x[:, 1], [-1, -1, 1, 1])
        self.assertEqual(decode(times, scores, 1, .6, 8, 2, 2, 0)[0]["start_s"], 29.5)
        self.assertEqual(len(decode(times, np.ones(4), 1, .3, 0, 2, 2, 0)), 2)

    def test_cache_identity_and_reordering(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.npz"
            np.savez(path, item_ids=["a", "b"], sources=[1, 1], features=[[1], [2]])
            self.assertEqual(aligned(path, 1, ["b", "a"], 1).tolist(), [[2], [1]])
            for source, ids in ((1, ["missing"]), (1, ["a", "a"]), (2, ["a"])):
                with self.assertRaises(ValueError):
                    aligned(path, source, ids, 1)

    def test_review_margin_separate_from_strict_scoring(self):
        rows = [dict(start_s=1, end_s=4), dict(start_s=7, end_s=9)]
        self.assertEqual(review_windows(rows, 0, 10), [dict(start_s=0, end_s=10)])
        self.assertEqual(rows[0]["end_s"], 4)

    def test_reject_duplicate_sources(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            loso([{"video": "A"}, {"video": "A"}])


if __name__ == "__main__":
    unittest.main()
