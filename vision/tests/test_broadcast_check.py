"""Broadcast reliability should veto a conclusion without removing the play."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from broadcast_check import between, check, decision, interruptions, opening


def frames(start, stop, motion=100):
    return [dict(t=(i+.5)/10, motion=motion) for i in range(start*10, stop*10)]


def rally():
    score = dict(before=[3, 0], after=[4, 0])
    row = dict(id="r1", set=1, start=1, end=4, a=score, b=deepcopy(score))
    report = dict(id="r1", end=4, readings="team", winner="team", status="consistent",
                  delayed=None, changes=[dict(t=5)])
    wall = dict(status="increment", states=[dict(score=[0, 3], lo=2), dict(score=[0, 4], lo=5)],
                side="team")
    return row, report, dict(wall=wall)


class Picture(unittest.TestCase):
    def test_still_across_chunk_boundary(self):
        data = frames(0, 3)
        for f in data[15:26]:
            f["motion"] = 2
        self.assertEqual(interruptions(data, [(0, 2), (2, 3)]),
                         [dict(kind="still", start=1.5, end=2.6)])

    def test_only_detect_missing_inside_a_requested_window(self):
        data = frames(0, 1) + frames(5, 6)
        self.assertFalse(interruptions(data, [(0, 1), (5, 6)]))
        missing, = interruptions(data, [(0, 6)])
        self.assertEqual(missing, dict(kind="missing", start=.95, end=5.05))
        self.assertEqual(interruptions([], [(0, 2)]), [dict(kind="missing", start=0, end=2)])

    def test_sustained_stutter_and_short_still(self):
        data = frames(0, 3, 0)
        for f in data[::5]:
            f["motion"] = 90
        fault, = interruptions(data, [(0, 3)])
        self.assertEqual(fault["kind"], "stutter")
        self.assertFalse(interruptions(data[:9]+frames(1, 3), [(0, 3)]))


class Score(unittest.TestCase):
    def test_absolute_score_matters_even_if_the_winning_side_matches(self):
        row, report, court = rally()
        self.assertEqual(decision(row, report, court, "right", [])["side"], "team")
        for state in court["wall"]["states"]:
            state["score"][0] = 8
        result = decision(row, report, court, "right", [])
        self.assertIsNone(result["side"])
        self.assertIn("wall_mismatch", result["reasons"])

    def test_interruptions_before_and_after_the_last_evidence(self):
        row, report, court = rally()
        report.update(changes=[], winner=None, status="unknown", delayed=dict(agrees=True, after=8))
        for t in (1, 4.5, 7):
            result = decision(row, report, court, "right", [dict(start=t, end=t+1)])
            self.assertEqual(result["reasons"], ["interrupted"])
            self.assertIsNone(result["side"])
        result = decision(row, report, court, "right", [dict(start=9, end=12)])
        self.assertEqual(result["evidence"], ["delayed_graphic", "wall"])
        self.assertEqual(result["side"], "team")

    def test_disagreement_overrides_support(self):
        row, report, court = rally()
        for state in ("multiple_changes", "conflict"):
            report.update(status=state, winner=None)
            self.assertEqual(decision(row, report, court, "right", [])["status"], "review")
        report.update(status="unknown", delayed=dict(agrees=False, after=9))
        self.assertIn("graphic_conflict", decision(row, report, court, "right", [])["reasons"])
        report.update(delayed=None, changes=[])
        self.assertEqual(decision(row, report, court, None, [])["reasons"], ["no_score_support"])
        self.assertEqual(decision(row, report, court, "right", [])["evidence"], ["wall"])
        row["b"] = None
        self.assertIsNone(decision(row, report, court, "right", [])["side"])

    def test_jump_between_rallies_is_not_an_extra_point(self):
        row, report, court = rally()
        previous = dict(row, id="r0", start=0, end=.5)
        audit = dict(rows=[court], team_side={"1": "right"}, openings=[])
        args = ([previous, row], [report], [], audit, frames(0, 7), [(0, 7)])
        original = deepcopy(args)
        result = check(*args)
        self.assertEqual(args, original)
        self.assertEqual(len(result["rows"]), 1)
        self.assertEqual(result["score_gaps"][0]["following"], "r1")
        self.assertEqual(result["rows"][0]["reasons"], ["score_gap_before"])
        self.assertIsNone(result["rows"][0]["side"])
        self.assertFalse(list(between([previous, dict(row, set=2)], {"r1"})))

    def test_end_of_file_inside_play_or_after_support(self):
        row, report, court = rally()
        audit = dict(rows=[court], team_side={"1": "right"}, openings=[])
        for length in (3, 7):
            result = check([row], [report], [], audit, frames(0, length), [(0, length)], length)
            self.assertEqual(result["rows"][0]["status"], "review" if length == 3 else "supported")
            self.assertEqual([x["kind"] for x in result["interruptions"]],
                             ["truncated"] if length == 3 else [])

    def test_return_to_court_is_not_a_score_only_recovery(self):
        gap = dict(id="r1", start=0, end=20, after_return=0, scores=[[4, 0]],
                   candidates=[dict(start=3, end=9)])
        cue = dict(index=0, near_signal=True, nearby_wall=True, inspect_first=True)
        court = dict(wall=dict(status="ambiguous"), after_return=rally()[2]["wall"], candidates=[cue])
        original = deepcopy((gap, court))
        self.assertEqual(opening(gap, court, [], "right")["inspect_first"], [0])
        result = opening(gap, court, [dict(start=4, end=6)], "right")
        self.assertFalse(result["inspect_first"])
        self.assertTrue(result["review"])
        self.assertEqual(result["candidates"][0]["reason"], "interrupted")
        self.assertEqual((gap, court), original)
        self.assertFalse(opening(gap, court, [], "left")["inspect_first"])
        cue["near_signal"] = False
        self.assertFalse(opening(gap, court, [], "right")["inspect_first"])


if __name__ == "__main__":
    unittest.main()
