import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import player51_context as context
import player51_return as recovery


def person(x, number=51, shoe=0.):
    return dict(box=[x, 30, x+34, 130], direct_confidence=.77, shoe=shoe,
                number=[float(number == n) for n in (None, 51, 57, 42)])


def scene(path, groups):
    return (dict(times=[i*.2 for i in range(len(path))], groups=groups, cuts=[]),
            [dict(person=q, reason="keep", phase="unknown") for q in path])


class PlayerReturn(unittest.TestCase):
    def setUp(self):
        self.target = person(80)
        self.rival = person(250, 57)
        self.unknown = person(78, None)
        self.trail = [person(80+i*2) for i in range(5)]

    def test_return_on_other_side_after_four_seconds(self):
        path = [person(320)]*4 + [self.rival]*25
        groups = [[c] for c in path]
        for group, c in zip(groups[-5:], self.trail):
            group.append(c)
        d, rows = scene(path, groups)
        result = recovery.recover(d, rows)
        self.assertEqual([o["person"] for o in result[-5:]], self.trail)
        self.assertTrue(all(o["status"] == "review_57" for o in result[4:24]))
        self.assertTrue(all(o["person"] is self.rival for o in result[4:24]))
        self.assertIs(rows[-1]["person"], self.rival)

    def test_backward_only_when_rival_is_repeated(self):
        for other, expected in ((self.rival, "backward"), (person(250, None), "keep")):
            path = [other]*10 + self.trail
            groups = [[c] for c in path]
            groups[9].append(self.unknown)
            d, rows = scene(path, groups)
            result = recovery.recover(d, rows)
            self.assertEqual(result[9]["status"], expected)

    def test_missing_positions_can_be_recovered_by_shoes(self):
        alt = person(160, None, .97)
        d, rows = scene([None]*12, [[]]*9+[[alt]]*3)
        result = recovery.recover(d, rows)
        self.assertEqual([o["person"] for o in result], [None]*9+[alt]*3)
        self.assertIsNone(rows[-1]["person"])

    def test_no_vote_from_duplicates_or_a_single_number(self):
        alt = person(140, None)
        groups = [[self.rival, alt] for _ in range(10)]
        groups[6] += [self.target]*5
        d, rows = scene([self.rival]*10, groups)
        result = recovery.recover(d, rows)
        self.assertTrue(all(o["person"] is self.rival for o in result))

    def test_competing_chains_preserve_the_old_coordinates(self):
        d, rows = scene([self.rival]*10, [[self.rival, self.target, person(155)]]*10)
        result = recovery.recover(d, rows)
        self.assertTrue(all(o["status"] == "review_57" for o in result))

    def test_cuts_side_restarts_and_protected_intervals(self):
        for boundary in ("cut", "gap", "exit", "review_exit", "edge_recovery", "serve_setup"):
            with self.subTest(boundary=boundary):
                d, rows = scene([self.rival]*11, [[self.rival]]*7+[[self.rival, self.target]]*4)
                if boundary == "cut":
                    d["cuts"] = [9]
                elif boundary == "gap":
                    d["times"][9:] = [4., 4.2]
                elif boundary == "serve_setup":
                    rows[9]["phase"] = boundary
                else:
                    rows[9]["reason"] = boundary
                self.assertTrue(all(o["person"] is self.rival for o in recovery.recover(d, rows)))

    def test_rejects_bad_timelines(self):
        d, rows = scene([self.rival]*2, [[], []])
        for ts in ([1.], [1., 1.], [1., float("nan")], [2., 1.]):
            with self.assertRaises(ValueError):
                recovery.recover(dict(d, times=ts), rows)

    def test_match_shirt_motion_behind_fixed_white_tape(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("local vision dependencies required")
        image = np.random.default_rng(42).integers(0, 170, (150, 320), dtype=np.uint8)
        frames = [np.roll(image, i, axis=1) for i in (0, 4)]
        for im in frames:
            im[53:61] = 255
        first = person(84)
        proposed = recovery.follow(frames.__getitem__, 1, 0, first, first)
        self.assertEqual(proposed["box"], self.target["box"])
        frames[0][:] = 0
        self.assertIsNone(recovery.follow(frames.__getitem__, 1, 0, first, first))

    def test_opt_in_csv_preserves_original_track_and_context(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video, source = root/"video", root/"flow.csv"
            source.write_text("time_s,track_id,flow_motion,flow_x1,flow_y1,flow_x2,flow_y2\n"
                              "1.0,007,start,250,30,284,130\n")
            cache = dict(schema="volleytag.dense-fused-candidates.v1", video=str(video),
                         times=[1.], candidate_sets=[[]])
            d, rows = scene([self.rival], [[]])
            rows[0]["visibility"] = "tracked"
            with patch.object(context, "sample", return_value=d), \
                    patch.object(context, "classify", return_value=rows), \
                    patch.object(recovery, "recover_video") as mock:
                args = video, cache, source
                context.annotate(*args, root/"plain", "far", None, None, None)
                mock.assert_not_called()
                mock.return_value = [dict(person=self.target, status="identity")]
                context.annotate(*args, root/"augmented", "far", None, None, None, recover=True)
            with (root/"plain").open() as a, (root/"augmented").open() as b:
                old, new = next(csv.DictReader(a)), next(csv.DictReader(b))
                self.assertEqual(old, {k: new[k] for k in old})
                self.assertNotIn("return_status", old)
                self.assertEqual((new["track_id"], new["context_x1"], new["return_x1"]),
                                 ("007", "250", "80"))
