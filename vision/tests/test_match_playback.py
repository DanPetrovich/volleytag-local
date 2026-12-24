"""Read-only continuous playback uses the sealed predictions and no review data."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import match_playback as playback
from action_audit import predict


class MatchPlaybackTest(unittest.TestCase):
    def setUp(self):
        runs = Path("vision/runs")
        runs.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=runs)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        video = self.folder/"source.mp4"
        video.touch()
        event = dict(time_s=5., action="attack", result="kill", status="likely", note="</script>")
        second = dict(event, time_s=8., action="defense", result=None, status="check")
        a = dict(events=[event, second], before=[0, 0], after=[1, 0])
        b = dict(a, events=[event])
        rows = predict([dict(id="r1", start=4., end=10., set=1, a=a, b=b)])
        self.game = dict(title="Матч", video="/"+video.as_posix(), paired=True, rows=rows)

    def test_only_draft_fields_are_embedded_and_html_is_escaped(self):
        g = self.game
        g.update(checks={"human": "private-answer"}, answers="private-answer")
        g["rows"][0]["journal"] = ["private-answer"]
        g["rows"][0]["proposals"][0]["votes"].append({"note": "private-answer"})
        old = copy.deepcopy(g)
        dest = self.folder/"watch"
        text = playback.build([g], dest).read_text(encoding="utf-8")
        self.assertEqual(g, old)
        self.assertNotIn("private-answer", text)
        self.assertNotIn("__PLAYER__", text)
        data = json.loads(text.split('type="application/json">')[1].split("</script>")[0])
        first, second = data[0]["rows"][0]["events"]
        self.assertEqual(first["note"], "</script>")
        self.assertFalse(first["reserve"])
        self.assertTrue(second["reserve"])
        self.assertIsNone(second["result"])
        with self.assertRaises(FileExistsError):
            playback.build([g], dest)

    def test_gap_is_flagged_without_inventing_a_rally(self):
        r, = self.game["rows"]
        self.game["rows"].append(dict(r, id="r2a", start=15., end=19., before=[1, 1], proposals=[]))
        self.game["rows"].append(dict(r, id="r3", start=25., end=29., set=2, proposals=[]))
        rows = playback.presentation(self.game)["rows"]
        self.assertEqual([x["gap"] for x in rows], [False, True, False])
        self.assertEqual(rows[1]["events"], [])

    def test_reject_bad_media_times_labels_and_duplicate_tracks(self):
        with self.assertRaises(ValueError):
            playback.presentation(dict(self.game, video="/README.md"))
        for changes in (dict(t=20), dict(t=float("nan")), dict(result="ace")):
            g = copy.deepcopy(self.game)
            if "t" in changes:
                changes["time_s"] = changes.pop("t")
            g["rows"][0]["proposals"][0].update(changes)
            with self.assertRaises(ValueError):
                playback.presentation(g)
        with self.assertRaises(ValueError):
            playback.presentation(dict(self.game, tracks=[[0., .3, .4, .2]]*2))

    def test_tracker_is_optional_and_does_not_invent_locations_in_a_gap(self):
        sample = dict(t=6., supported=True, status="keep", box=[10, 20, 30, 60])
        track = dict(height=100, width=200, samples=[
            sample, dict(sample, t=7., status="review_57"), dict(sample, t=8., supported=False)])
        with patch("night_tracking.load_track", return_value=track):
            self.assertEqual(playback.positions(self.game["rows"], None, .08), [[6.08, .1, .2, .4]])


if __name__ == "__main__":
    unittest.main()
