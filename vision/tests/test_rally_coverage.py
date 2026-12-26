"""A reserved candidate is not a miss. Evidence after a replay must survive selection."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_rally_coverage import compare, trials
from rally_coverage import coverage_counts, coverage_playlist, extended_proposals, visible_contacts
from rally_recall import proposals, sweep


def row(key="r1", decision="review"):
    return dict(id=key, start=10, end=20, set=1, decision=decision, partial=True,
                reason="boundary", readings=[])


def sightings(*times):
    return [dict(time_s=t, action="defense") for t in times]


class Visible(unittest.TestCase):
    def test_partial_play_retains_two_visible_contacts_but_no_automatic_grade(self):
        src = [row()]
        views = {"r1": [sightings(12, 16), sightings(12.2, 15.8)]}
        copy = deepcopy((src, views))
        report = coverage_playlist(src, [], views)
        self.assertEqual(copy, (src, views))
        self.assertEqual(report["extras"][0]["times"], [12.1, 15.9])
        item, = report["items"]
        self.assertEqual((item["start"], item["end"]), (10, 20))
        self.assertNotIn("result", item)
        self.assertNotIn("winner", item)

    def test_no_single_or_duplicate_contact_or_reused_time(self):
        for a, b in [([12], [12]), ([12, 12.3], [12.01, 12.4]), ([12, 14], [12]),
                     ([12, 16], [12.3, 17]), ([10.1, 14], [10.2, 14])]:
            self.assertFalse(visible_contacts(row(), [sightings(*a), sightings(*b)]))

    def test_block_or_disputed_type_does_not_count_as_two_visible_actions(self):
        for action in ("block", "serve", "other", "attack"):
            a, b = sightings(12, 16), sightings(12.1, 16.3)
            b[1]["action"] = action
            if action != "attack":
                a[1]["action"] = action
            self.assertFalse(visible_contacts(row(), [a, b]))

    def test_no_change_to_excluded_full_or_discontinuous_rallies(self):
        for r in (row(decision="skip"), dict(row(), partial=False), dict(row(), gap={"end": 10})):
            self.assertFalse(visible_contacts(r, [sightings(12, 16), sightings(12, 16)]))

    def test_reference_partitions_review_exclusion_and_outside(self):
        rows = [row("k", "keep"), row("s"), row("r"), row("x", "skip")]
        items = [dict(id="k"), dict(id="s"), dict(start=1, end=4)]
        self.assertEqual(coverage_counts(rows, items, {"k", "s", "r", "x", "z"}),
                         dict(reference=5, automatic=1, suggested=1, review_only=1,
                              excluded=["x"], outside=["z"]))
        for bad in (items[1:], items+[items[0]], items+[dict(id="x")]):
            with self.assertRaises(ValueError):
                coverage_counts(rows, bad, {"r"})


class BlankTime(unittest.TestCase):
    gap = dict(start=10, end=46, kind="between")

    def test_sparse_evidence_needs_time_away_from_known_plays(self):
        ts = [18, 19.2, 20.5]
        self.assertFalse(proposals(ts, self.gap))
        c, = extended_proposals(ts, self.gap)
        self.assertEqual((c["start"], c["end"]), (12, 26.5))
        self.assertFalse(extended_proposals(ts[:2], self.gap))
        self.assertFalse(extended_proposals(ts, dict(self.gap, end=25)))
        self.assertFalse(extended_proposals([15.1, 15.2, 16], self.gap))
        self.assertFalse(extended_proposals([43, 43.1, 43.5], self.gap))

    def test_strict_clip_is_preserved_and_overlaps_do_not_duplicate_time(self):
        times = [16+i*.1 for i in range(10)]+[22, 23, 24]
        strict, = proposals(times, self.gap)
        result, = extended_proposals(times, self.gap)
        self.assertLessEqual(result["start"], strict["start"])
        self.assertGreaterEqual(result["end"], strict["end"])
        self.assertEqual(result["end"], 30)
        self.assertIn(strict["arcs"][0], result["arcs"])

    def test_replay_mask_also_applies_to_sparse_route(self):
        frames = [dict(t=2, motion=100)]
        r = dict(row(), before=[0, 0], start=18)
        with patch("rally_recall.samples", return_value=frames), \
                patch("broadcast_check.interruptions", return_value=[]), \
                patch("rally_recall.airborne", side_effect=[[7, 8, 9], []]), \
                patch("rally_recall.exclusions", return_value=[(6, 9)]) as masks:
            result, = sweep(None, "lock", [r], 20, None, only=True, coverage=True)
            self.assertTrue(result["unfiltered"])
            self.assertFalse(result["clips"])
            self.assertTrue(masks.call_args.args[-1])


class Removal(unittest.TestCase):
    rows = [dict(start=10, end=13), dict(start=40, end=44), dict(start=60, end=63)]

    def test_padding_is_not_evidence_and_no_score_leaks(self):
        def find(gap):
            self.assertFalse(gap["check"])
            return [36, 37, 38]

        rows = [dict(r, before=[1, 2], after=[2, 2], gap=True) for r in self.rows]
        result = compare(rows, 5, 65, find)
        self.assertEqual(result["extended"]["found"], 0)
        self.assertEqual(result["extended"]["pauses"], 4)
        with self.assertRaises(ValueError):
            compare(rows[::-1], 5, 65, find)

    def test_weak_signal_inside_play_and_time_cap(self):
        rows = [*self.rows, dict(start=130, end=135)]
        result = compare(rows, 5, 140, lambda gap: [41, 42, 43])
        self.assertEqual(result["extended"]["hidden"], 4)
        self.assertEqual(result["strict"]["found"], 0)
        self.assertEqual(result["extended"]["full"], 1)
        self.assertEqual(result["extended"]["alerts"], 0)
        hidden, gap = list(trials(rows, 5, 140))[-1]
        self.assertEqual(hidden["start"], 130)
        self.assertIsNone(gap)


if __name__ == "__main__":
    unittest.main()
