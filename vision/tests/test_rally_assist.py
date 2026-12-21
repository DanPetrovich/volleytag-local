import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from review_coverage import coverage, join_hints, live_coverage, reviewed_intervals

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

    def test_short_internal_gaps_only_and_no_changes_to_original_candidates(self):
        clip = dict(self.clip, windows=[dict(start_s=1, end_s=6)], candidates=[dict(start_s=2, end_s=5)])
        other = dict(self.adjacent, windows=[dict(start_s=10, end_s=12), dict(start_s=17, end_s=18)])
        self.assertEqual(len(join_hints([clip, other])["windows"]), 3)
        guarded = join_hints([clip, other], min_pause_s=5)
        self.assertEqual(guarded["windows"], [dict(start_s=1, end_s=12), dict(start_s=17, end_s=18)])
        self.assertEqual(guarded["candidates"], clip["candidates"])
        self.assertEqual(clip["windows"][0]["end_s"], 6)
        for value in (float("nan"), -1, float("inf")):
            with self.assertRaises(ValueError):
                join_hints([clip], value)

    def test_empty_hints_do_not_accelerate_all_video(self):
        stats = coverage(dict(self.clip, windows=[]), [])
        self.assertEqual(stats["normal_fraction"], 1.)
        self.assertIsNone(stats["mark_coverage"])

    def test_partial_live_play_short_rallies_and_clipped_edges(self):
        rallies = [dict(start_s=a, end_s=b, clipped=clipped, start_confidence="inferred",
                        end_confidence="exact") for a, b, clipped in
                   [(0, 1, True), (1, 2, False), (3, 7, False), (7.5, 9.5, False)]]
        self.assertEqual(live_coverage(self.clip, rallies),
                         dict(rallies=3, clipped_excluded=1, full=1, fully_accelerated=1,
                              short=2, short_full=1, live_s=7., live_normal_s=4.,
                              accelerated_s=3., accelerated_by_part=dict(
                                  whole=dict(rallies=1, seconds=1.), start=dict(rallies=1, seconds=2.),
                                  inside=dict(rallies=0, seconds=0.), end=dict(rallies=0, seconds=0.)),
                              live_normal_fraction=4 / 7))
        self.assertEqual(live_coverage(dict(self.clip, windows=[]), rallies)["full"], 3)
        with self.assertRaises(ValueError):
            live_coverage(self.clip, rallies[::-1])

    def test_acceleration_counts_a_rally_once_per_part_and_partitions_seconds(self):
        windows = [dict(start_s=a, end_s=b) for a, b in [(0, 1), (2, 3), (4, 5), (7, 8), (9, 10)]]
        rally = dict(start_s=1, end_s=9, start_confidence="inferred", end_confidence="exact")
        result = live_coverage(dict(self.clip, windows=windows), [rally])
        parts = result["accelerated_by_part"]
        self.assertEqual(parts["whole"], dict(rallies=0, seconds=0))
        self.assertEqual(parts["start"], dict(rallies=1, seconds=1))
        self.assertEqual(parts["inside"], dict(rallies=1, seconds=3))
        self.assertEqual(parts["end"], dict(rallies=1, seconds=1))
        self.assertEqual(result["accelerated_s"], 5)
        self.assertEqual(result["live_s"], result["live_normal_s"] + result["accelerated_s"])
        for rows, hints in (([], windows), ([rally], []), ([dict(rally, clipped=True)], windows)):
            stats = live_coverage(dict(self.clip, windows=hints), rows)
            self.assertEqual(stats["accelerated_s"], 0)
            self.assertTrue(all(not p["rallies"] for p in stats["accelerated_by_part"].values()))

    def test_only_matching_reviewed_development_timelines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, answers = (Path(tmp) / s for s in ("queue.json", "answers.json"))
            queue = dict(self.clip, kind="volleytag.rally-interval-timeline-review-queue",
                         split="calibration", frozen_tests_used=False)
            path.write_text(json.dumps(queue))
            result = dict(kind="volleytag.rally-interval-timeline-results", queue=str(path),
                          split="calibration", frozen_tests_used=False,
                          rallies=[dict(id="r", start_s=6, end_s=10, start_confidence="exact",
                                        end_confidence="inferred")],
                          audit_answers={"r": dict(decision="added")})
            answers.write_text(json.dumps(result))
            self.assertEqual(reviewed_intervals(self.clip, path, answers)["full"], 1)
            for change in (dict(pending_start={}), dict(queue="wrong"), dict(video="other.mp4"),
                           dict(frozen_tests_used=True), dict(split="frozen_eval"), dict(audit_answers={})):
                answers.write_text(json.dumps(dict(result, **change)))
                with self.assertRaises(ValueError):
                    reviewed_intervals(self.clip, path, answers)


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
