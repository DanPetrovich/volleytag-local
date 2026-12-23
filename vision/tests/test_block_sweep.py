"""An extra block replay must never replace a rally or a previous marker."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import block_sweep as ball
import night_sweep as sweep
from night_tracking import cache_file, signature
from paired_review import digest, encode, read
from participation import review_data


COURT = {"net": [60, 200, 580, 200], "tape": [60, 100, 580, 100]}
ROW = dict(id="r1", set=1, start=1., end=3.)
TRACK = dict(width=640, height=360, samples=[
    dict(t=1.92, box=[290, 90, 330, 187], supported=True)])
FLIGHT = [[2+i*.04, [[310+i*6, 90-abs(i)*5, 1.]]] for i in range(-4, 5)]


class BallTest(unittest.TestCase):
    def test_change_between_frames_is_a_candidate(self):
        items = ball.find_passes(FLIGHT, COURT, TRACK, .08, ROW)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["t"], 2.)
        self.assertGreater(items[0]["bend"], 1.)
        self.assertGreater(items[0]["player"], .99)

    def test_straight_flight_and_missing_central_box_are_allowed(self):
        straight = [[2+i*.04, [[310+i*6, 90, 1.]]] for i in range(-4, 5)]
        track = dict(TRACK, samples=[dict(t=2., box=None), *TRACK["samples"]])
        self.assertEqual(len(ball.find_passes(straight, COURT, track, 0., ROW)), 1)

    def test_stationary_or_unrelated(self):
        still = [[t, [[310, 90, 1.]]] for t, _ in FLIGHT]
        for samples, track, row in [
            (still, TRACK, ROW), (FLIGHT, dict(TRACK, samples=[]), ROW),
            (FLIGHT, TRACK, dict(ROW, start=2.2)),
            (FLIGHT, dict(TRACK, samples=[dict(t=2., box=[90, 90, 130, 180])]), ROW)
        ]:
            self.assertFalse(ball.find_passes(samples, COURT, track, .08, row))

    def test_invalid_court(self):
        for tape in ([50, 90, 50, 100], [100, 100, 550, 210], [0, -1, 150, 100]):
            with self.assertRaises(ValueError):
                ball.region(dict(COURT, tape=tape))


class SweepTest(unittest.TestCase):
    def test_suppress_only_already_shown_block_in_same_rally(self):
        events = [dict(t=t, x=310, y=90) for t in (1., 4.01, 7.)]
        rows = [dict(ROW, end=9, passes=events), dict(ROW, id="r2", passes=events[:1])]
        old = [dict(id="r1-1", rally="r1", time_s=2.5, block=True),
               dict(id="r1-2", rally="r1", time_s=7., block=False, block_review=True),
               dict(id="r1-3", rally="r1", time_s=4., block=False)]
        before = encode([rows, old])
        out = sweep.outside_replays(rows, old, {"r1": TRACK, "r2": TRACK}, .08)
        self.assertEqual([x["id"] for x in out], ["r1-n2", "r2-n1"])
        self.assertTrue(all(x["review_only"] and not x["block"] for x in out))
        self.assertEqual(before, encode([rows, old]))
        with self.assertRaises(ValueError):
            sweep.outside_replays(rows, out, {"r1": TRACK, "r2": TRACK}, .08)

    def test_scan_requires_complete_tracks(self):
        with TemporaryDirectory() as folder, self.assertRaises(ValueError):
            sweep.scan(Mock(), [ROW], {}, COURT, Path(folder), "recording")

    @patch("night_sweep.observe", return_value=FLIGHT)
    @patch("night_sweep.Source")
    @patch("night_sweep.source_data")
    @patch("night_contact.strip", return_value=[])
    def test_skipped_rally_end_to_end(self, strip, source, reader, observe):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            cache = folder/"tracker"/("a"*64)
            cache.mkdir(parents=True)
            path = cache_file(cache, ROW)
            path.write_text(encode(dict(track=TRACK, lock=signature([cache.name, path.name, TRACK]))))
            src = dict(video="/movie", lock="a", rows=[dict(ROW, decision="skip", readings=[])])
            source.return_value = (src, "movie", "b", [])
            movie = reader.return_value
            movie.capture.get.side_effect = {3:640, 4:360}.__getitem__
            movie.fps, movie.offset = 25., .08
            old = dict(schema=1, video="/movie", video_sha256="b", selection="a",
                       touch=False, tracker=cache.name, timeline=sweep.timeline(src["rows"]),
                       fps=25., offset=.08, legacy=False, items=[])
            temp = folder/"old.html"
            temp.write_text(sweep.page(movie, old))
            html = temp.rename(folder/("contact-"+digest(temp)+".html"))
            report = html.with_suffix(".json")
            report.write_text(encode(old))

            result = sweep.run(report, COURT)
            self.assertEqual(result, sweep.run(report, COURT))
            observe.assert_called_once_with(movie.capture, 25., .08, COURT, ROW)
            self.assertEqual(read(report), old)
            data = review_data(result)
            self.assertEqual(data["timeline"], old["timeline"])
            self.assertEqual(data["items"][0]["id"], "r1-n1")
            self.assertEqual(data["items"][0]["evidence"], dict(x=310, y=90))
            self.assertEqual(data["sweep_count"], 1)
            self.assertEqual(movie.capture.release.call_count, 2)

            packet = next((folder/"net-cache").glob("*.json"))
            packet.write_text(encode(dict(samples=FLIGHT, lock="changed")))
            with self.assertRaisesRegex(ValueError, "net cache"):
                sweep.run(report, COURT)
            report.write_text(encode(dict(old, items=[{}])))
            with self.assertRaisesRegex(ValueError, "differs"):
                sweep.run(report, COURT)
            html.write_text("changed")
            with self.assertRaisesRegex(ValueError, "intact"):
                sweep.run(report, COURT)
