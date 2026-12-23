import csv
import itertools
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import player51_context as context
import player51_pair as pair
import player51_return as recovery


def player(x, number, shoe=0.):
    return dict(box=[x, 30, x+34, 130], direct_confidence=.7, shoe=shoe,
                number=[float(number == n) for n in (None, 51, 57, 42)])


def scene(groups, prior):
    data = dict(groups=groups, times=[i*.2 for i in range(len(groups))], cuts=[])
    rows = [dict(phase="unknown", reason="keep", visibility="tracked", person=c) for c in prior]
    return data, rows, [dict(person=c, status="keep") for c in prior]


class JointTracking(unittest.TestCase):
    def setUp(self):
        self.target = player(80, 51, .95)
        self.peer = player(200, 57)

    def test_crossing_order_and_temporarily_unreadable_number(self):
        a = [player(x, 51, .95) for x in range(60, 201, 20)]
        b = [player(x, None if i in (2, 5) else 57) for i, x in enumerate(range(200, 59, -20))]
        groups = [sorted([x, y], key=lambda q: q["box"][0]) for x, y in zip(a, b)]
        result = pair.track(*scene(groups, a))
        self.assertEqual([x["person"] for x in result], a)
        self.assertEqual([x["peer"] for x in result], b)

    def test_score_matches_exhaustive_search_with_exclusions(self):
        frames = [pair.options([self.peer, self.target], c)
                  for c in (self.target, self.peer, self.target)]
        times = [0., .1, .4]
        choices = [[(a, b) for a in left for b in right if not a or not b or not pair.same(a, b)]
                   for left, right in frames]

        def score(path):
            reward = sum((a.primary if a else 0)+(b.partner if b else 0) for a, b in path)
            for i in range(1, len(path)):
                for previous, current in zip(path[i-1], path[i]):
                    reward -= pair.transition(previous, current, times[i]-times[i-1])
            return reward

        best = pair.joint_path(times, frames)
        self.assertAlmostEqual(score(best), max(map(score, itertools.product(*choices))))

    def test_isolated_exchange_and_nearby_third_player(self):
        first = dict(person=self.target, peer=self.peer, status="keep")
        data, rows, prior = scene([[self.target, self.peer]]*3, [self.target]*3)
        for intruder in (self.target, player(290, 42)):
            swapped = dict(person=self.peer, peer=intruder, status="separated")
            seq = [first, swapped, first]
            with patch.object(pair, "segment", return_value=seq):
                result = pair.track(data, rows, prior)
                self.assertEqual(result[1], dict(first, status="realigned"))
                self.assertEqual(pair.track(data, rows, prior, realign=False), seq)
                rows[1]["phase"] = "serve_setup"
                self.assertEqual(pair.track(data, rows, prior), seq)
                rows[1]["phase"] = "unknown"
            self.assertIs(seq[1], swapped)

    def test_two_sided_repair_never_fills_a_gap_or_crosses_cut(self):
        a = dict(person=self.target, peer=self.peer, status="keep")
        bad = dict(person=self.peer, peer=self.target, status="separated")
        gap = dict(person=None, peer=self.peer, status="uncertain")
        d, rows, old = scene([[self.target, self.peer]]*3, [self.target]*3)
        with patch.object(pair, "segment", return_value=[a, gap, a]):
            self.assertEqual(pair.track(d, rows, old)[1], gap)
        d["cuts"] = [2]
        with patch.object(pair, "segment", side_effect=[[a, bad], [a]]):
            self.assertEqual(pair.track(d, rows, old)[1], bad)

    def test_separate_rival_from_player_without_rewriting_prior(self):
        groups = [[self.peer, self.target]]*8
        data, rows, old = scene(groups, [self.peer]*8)
        out = pair.track(data, rows, old)
        self.assertEqual(out, [dict(status="separated", person=self.target, peer=self.peer)]*8)
        self.assertTrue(all(o["person"] is self.peer for o in old))

    def test_one_visible_player_does_not_fill_both_slots(self):
        groups = [[self.peer, player(203, 57)]]*6
        result = pair.track(*scene(groups, [self.peer]*6))
        self.assertTrue(all(x["status"] == "uncertain" and x["person"] is None
                            and x["peer"] == self.peer for x in result))
        result = pair.track(*scene(groups, [None]*6))
        self.assertTrue(all(x["person"] is None and x["peer"] for x in result))

    def test_votes_cannot_cross_cuts_or_come_from_duplicates(self):
        for boundary in ("cut", "gap"):
            data, rows, old = scene([[self.peer]*4]*2, [self.peer]*2)
            if boundary == "cut":
                data["cuts"] = [1]
            else:
                data["times"] = [0., 1.]
            old[1]["status"] = "review_57"
            out = pair.track(data, rows, old)
            self.assertEqual([x["peer"] for x in out], [None, None])
            self.assertEqual([x["status"] for x in out], ["keep", "review_57"])

    def test_protected_positions_do_not_change(self):
        data, rows, old = scene([[self.peer]]*6, [self.peer]*6)
        rows[1]["phase"] = "serve_setup"
        for row, reason in zip(rows[2:5], ("review_exit", "exit", "edge_recovery")):
            row["reason"] = reason
        out = pair.track(data, rows, old)
        self.assertEqual([q["person"] for q in out], [None]+[self.peer]*4+[None])
        self.assertTrue(all(q["peer"] is None for q in out[1:5]))

    def test_project_uses_both_anchors_and_rejects_disagreement(self):
        left = [pair.position(self.target)]*2+[None]+[pair.position(self.target)]*2
        times = [0., .2, .4, .6, .8]
        right = pair.position(self.peer)
        calls = []

        def match(images, start, end, current, seed):
            calls.append((images(start), images(end)))
            return current

        with patch.object(pair, "follow", side_effect=match):
            self.assertEqual(pair.project(times, lambda i: i, left, 2, right), self.target)
            self.assertEqual(calls, [(1, 2), (3, 2)])
        for guesses in ([self.target, player(130, 51)], [self.peer, self.peer]):
            with patch.object(pair, "follow", side_effect=guesses):
                self.assertIsNone(pair.project(times, lambda i: i, left, 2, right))

    def test_empty_frames_and_bad_timelines(self):
        data, rows, old = scene([[], []], [None]*2)
        self.assertEqual(pair.track(data, rows, old), [dict(person=None, peer=None, status="keep")]*2)
        for times in ([], [0.], [1., 1.], [-1., 0.], [0., float("nan")]):
            with self.assertRaises(ValueError):
                pair.track(dict(data, times=times), rows, old)

    def test_pair_csv_keeps_previous_fields_and_shares_video(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video, source, out = root/"video", root/"flow.csv", root/"paired.csv"
            source.write_text("time_s,track_id,flow_motion,flow_x1,flow_y1,flow_x2,flow_y2\n"
                              "0,007,start,200,30,234,130\n0.2,007,hold,200,30,234,130\n")
            data, rows, old = scene([[self.peer]]*2, [self.peer]*2)
            cache = dict(schema="volleytag.dense-fused-candidates.v1", video=str(video),
                         times=data["times"], candidate_sets=[[], []])
            frame = object()
            with patch.object(context, "sample", return_value=data), \
                    patch.object(context, "classify", return_value=rows), \
                    patch.object(recovery, "video_frames", return_value=nullcontext(frame)) as decoder, \
                    patch.object(recovery, "recover", return_value=old) as recover:
                counts = context.annotate(video, cache, source, out, "far", None, None, None, pair=True)
                decoder.assert_called_once_with(video, data)
                recover.assert_called_once_with(data, rows, frame)
                self.assertEqual(counts, {"uncertain": 2})
            with out.open() as handle:
                for row in csv.DictReader(handle):
                    self.assertEqual((row["track_id"], row["context_x1"], row["return_x1"]),
                                     ("007", "200", "200"))
                    self.assertEqual((row["pair_status"], row["pair51_x1"], row["pair57_x1"]),
                                     ("uncertain", "", "200"))
            with self.assertRaises(ValueError):
                context.annotate(video, cache, out, root/"copy", "far", None, None, None, pair=True)
