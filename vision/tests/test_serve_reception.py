"""An opening-serve review cannot delete an existing rally or score a contact."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import night_reception as night
import serve_reception as ball
from paired_review import encode, read
from point_review import build_queue

ROW = dict(id="r1", set=1, start=1., end=6., before=[0, 0], after=[1, 0])
TRACK = dict(width=1280, height=720, samples=[
    dict(t=1.96, box=[360, 185, 440, 285], supported=True)])
# Container time is .14 seconds ahead of decoded frame time.
FLIGHT = [[2.10+i*.04, [[400+6*i, 220-abs(i)*14, .95]]] for i in range(-6, 7)]


class ReceptionTest(unittest.TestCase):
    def test_return_and_missing_impact(self):
        for gap in (0, 1, 2):
            samples = [[t, hits if abs(i-6) >= gap else []] for i, (t, hits) in enumerate(FLIGHT)]
            hit = ball.propose(samples, TRACK, .14, ROW, "opponent")
            self.assertAlmostEqual(hit["time_s"], 2.10, delta=.081)
            self.assertTrue(hit["review_only"])
            self.assertIsNone(hit["result"])
            self.assertEqual(hit["action"], "reception")
            if gap:
                # The winning point can also be the last visible incoming frame.
                peaks = ball.candidates(samples, TRACK, .14, ROW)
                self.assertTrue(any(x.get("bridged") and x["time_s"] == 2.10 for x in peaks))

    def test_own_serve_no_track_or_wrong_time(self):
        self.assertIsNone(ball.propose(FLIGHT, TRACK, .14, ROW, "own"))
        self.assertIsNone(ball.propose(FLIGHT, dict(TRACK, samples=[]), .14, ROW, None))
        self.assertIsNone(ball.propose(FLIGHT, TRACK, 1.6, ROW, None))
        self.assertIsNone(ball.propose(FLIGHT, TRACK, .14, dict(ROW, end=1.8), None))
        self.assertIsNone(ball.propose(FLIGHT, TRACK, .14, dict(ROW, start=2.1), None))

    def test_distant_or_static_ball(self):
        for x, dx in ((400, 0), (600, 8)):
            samples = [[t, [[x+(i-6)*dx, 215, 1.]]] for i, (t, _) in enumerate(FLIGHT)]
            self.assertIsNone(ball.propose(samples, TRACK, .14, ROW, None))

    def test_coincident_straight_flight_is_only_a_review(self):
        samples = [[t, [[400+(i-6)*8, 215, 1.]]] for i, (t, _) in enumerate(FLIGHT)]
        hit = ball.propose(samples, TRACK, .14, ROW, None)
        self.assertEqual(hit["bend"], 0)
        self.assertTrue(hit["review_only"])
        self.assertIsNone(hit["result"])

    def test_continuity_only(self):
        r2 = dict(ROW, id="r2", start=7., end=9., before=[1, 0], after=[1, 1])
        r3 = dict(r2, id="r3", start=12., end=16., before=[1, 1])
        for r, server in [(r3, "opponent"), (dict(r3, set=2), None),
                          (dict(r3, before=[1, 2]), None), (dict(r3, before=None), None)]:
            seq = list(night.schedule([ROW, r2, r]))
            self.assertEqual([x[1] for x in seq], [None, "own", server])
        self.assertIsNone(list(night.schedule([dict(ROW, before=None), r2]))[1][1])
        with self.assertRaises(ValueError):
            list(night.schedule([ROW, ROW]))

    def test_deduplicate_by_action_not_by_rally_participation(self):
        item = ball.propose(FLIGHT, TRACK, .14, ROW, None)
        rows = [dict(ROW, proposal=item)]
        views = {"r1": [[{"action": "attack"}], [], []]}
        self.assertEqual(night.additions(rows, views), [item])
        views["r1"][2].append({"action": "reception", "status": "check"})
        self.assertEqual(night.additions(rows, views), [])
        with self.assertRaises(ValueError):
            night.additions(rows, {})
        self.assertEqual(len(views["r1"][0]), 1)

    def test_full_timeline_and_cache_integrity(self):
        reader = SimpleNamespace(fps=25., offset=.14, capture=None)
        rows = [dict(ROW, decision="skip", journal=["ignored"]),
                dict(ROW, id="r2", start=7., end=9., before=[1, 0])]
        before = deepcopy(rows)
        tracks = {r["id"]: TRACK for r in rows}
        with TemporaryDirectory() as tmp, patch.object(night, "WEIGHTS", Path(__file__)), \
                patch.object(night, "observe", return_value=FLIGHT) as observe, \
                patch.object(night, "load_ball_model") as model:
            cache = Path(tmp)
            args = (reader, rows, tracks, cache, "source")
            report = night.scan(*args)
            self.assertEqual(report, night.scan(*args, cached_only=True))
            self.assertEqual([r["id"] for r in report["rows"]], ["r1", "r2"])
            self.assertTrue(report["rows"][0]["proposal"])
            self.assertIsNone(report["rows"][1]["proposal"])
            self.assertEqual(observe.call_args.args[3], ROW)
            self.assertEqual(rows, before)
            with self.assertRaisesRegex(ValueError, "missing"):
                night.scan(*args[:-1], "different", cached_only=True)
            model.assert_called_once()
            observe.assert_called_once()
            path, = cache.iterdir()
            path.write_text(encode(dict(read(path), samples=[])))
            with self.assertRaisesRegex(ValueError, "invalid"):
                night.scan(*args, cached_only=True)

    def test_replays_are_short_and_isolated_from_point_answers(self):
        item = ball.propose(FLIGHT, TRACK, .14, ROW, None)
        report = dict(rows=[ROW], items=[item], video="/vision/runs/demo/source.mp4")
        cards = night.cards(report, "Test")
        self.assertLess(cards[0]["end"], 3)
        with TemporaryDirectory() as tmp, patch("point_review.local", side_effect=lambda p, *args: str(p)):
            folder = Path(tmp)
            (folder/"point-answers.json").write_text("unchanged")
            page = build_queue(cards, folder, reception=True)
            self.assertIn('"reception":true', page.read_text())
            self.assertEqual(read(folder/"reception-answers.json")["answers"], {})
            with self.assertRaises(FileExistsError):
                build_queue(cards, folder, reception=True)
            self.assertEqual((folder/"point-answers.json").read_text(), "unchanged")


if __name__ == "__main__":
    unittest.main()
