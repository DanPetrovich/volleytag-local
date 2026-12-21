import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export_personal_reel as reel
import personal_rallies as pr
import visual_shortlist as visual


class VisualReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.root = Path("vision/runs/demo")
        self.root.mkdir(parents=True)
        video = self.root / "source.mp4"
        video.touch()
        self.hints = dict(kind="volleytag.rally-assist.v1", start_s=0, end_s=40, video=str(video),
                          windows=[], labels=["secret"], candidates=[
                              dict(start_s=t, end_s=t + 5, score=1, selected=True) for t in (1, 8, 20, 33)])
        self.clips = visual.prepare([self.hints])
        self.estimates = [dict(id=r["id"], index=r["index"], decision=d, note="private")
                          for r, d in zip(self.clips["cards"], ["yes", "not_play", "uncertain", "no"])]
        self.estimates[0]["time_s"] = 1.5

    def test_blind_proposals_and_development_only(self):
        self.assertEqual(set(self.clips), {"kind", "schema_version", "frozen_tests_used", "player", "video", "cards"})
        for row in self.clips["cards"]:
            self.assertEqual(set(row), {"index", "id", "start_s", "end_s"})
        self.assertEqual(self.clips["cards"][0]["end_s"], self.clips["cards"][1]["start_s"])
        for bad in (dict(set="3"), dict(split="test"), dict(frozen_tests_used=True), dict(candidates=[])):
            with self.assertRaises(ValueError):
                visual.prepare([dict(self.hints, **bad)])

    def test_import_preserves_unknowns_and_never_creates_answers(self):
        queue = self.root / "queue.json"
        for include in (False, True):
            forecast = visual.build(self.clips, self.estimates[::-1], include)
            self.assertEqual(forecast["selection_source"], "visual_review")
            self.assertEqual([r["selected"] for r in forecast["items"]], [True, False, include, False])
            self.assertEqual(forecast["items"][2]["visual_estimate"], "uncertain")
            self.assertNotIn("private", json.dumps(forecast))
            queue.write_text(json.dumps(forecast))
            self.assertEqual(len(reel.preview(queue)), 1 + include)
            with self.assertRaises(FileNotFoundError):
                reel.confirmed(queue)
        self.assertFalse((self.root / "queue-answers.json").exists())
        for bad in (dict(mode="audit"), dict(player=57), dict(frozen_tests_used=True)):
            queue.write_text(json.dumps(dict(forecast, **bad)))
            with self.assertRaises(ValueError):
                reel.preview(queue)

    def test_bad_joins_and_invalid_times_fail_closed(self):
        rows = self.estimates
        bad = [rows[:-1], [rows[1], *rows[1:]], [{}, *rows[1:]]]
        for fields in (dict(id="missing"), dict(index=2), dict(time_s=7), dict(time_s=True),
                       dict(time_s=float("nan")), dict(decision="no"), dict(decision="contact")):
            bad.append([dict(rows[0], **fields), *rows[1:]])
        for estimates in bad:
            with self.assertRaises(ValueError):
                visual.build(self.clips, estimates)
        self.clips["cards"][0]["start_s"] = 1
        with self.assertRaises(ValueError):
            visual.build(self.clips, rows)

    def test_new_output_does_not_shadow_answers(self):
        hints = self.root / "input.json"
        hints.write_text(json.dumps(self.hints))
        target = self.root / "new.json"
        answers = self.root / "new-answers.json"
        argv = ["visual_shortlist", "prepare", str(hints), "--output"]
        with patch("sys.stderr"), patch.object(sys, "argv", [*argv, str(answers)]), self.assertRaises(SystemExit):
            visual.main()
        self.assertFalse(answers.exists())
        answers.write_text("unchanged")
        with patch("sys.stderr"), patch.object(sys, "argv", [*argv, str(target)]), self.assertRaises(SystemExit):
            visual.main()
        self.assertFalse(target.exists())
        self.assertEqual(answers.read_text(), "unchanged")

    def test_sheets_cover_all_cards_and_keep_partial_pages(self):
        try:
            import cv2
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("needs vision dependencies")
        video = self.root / "sample.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 90))
        self.assertTrue(writer.isOpened())
        for i in range(400):
            writer.write(np.full((90, 160, 3), i // 2, dtype=np.uint8))
        writer.release()
        clips = visual.prepare([dict(self.hints, video=str(video))])
        target = self.root / "sheets"
        with self.assertRaises(ValueError):
            visual.sheets(clips, target, 11)
        with self.assertRaises(ValueError):
            visual.sheets(clips, Path("public"))
        self.assertEqual(visual.sheets(clips, target, 5), 8)
        self.assertEqual(len(list(target.glob("*.jpg"))), 8)
        last = cv2.imread(str(target / "004-02.jpg"))
        self.assertAlmostEqual(float(last[100, 100].mean()), 187, delta=4)
        self.assertLess(float(last[-100, -100].mean()), 3)
        with self.assertRaises(FileExistsError):
            visual.sheets(clips, target)


if __name__ == "__main__":
    unittest.main()
