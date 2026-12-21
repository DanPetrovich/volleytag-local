import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import action_draft as ad
import evaluate_action_draft as evaluation
import personal_rallies as pr


class DraftTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.root = Path("vision/runs/demo")
        self.root.mkdir(parents=True)
        video = self.root / "source 1.mp4"
        video.touch()
        self.work = self.root / "batches"
        self.output = self.root / "view"
        self.rows = [pr.item(str(video), i * 10, i * 10 + 7) for i in range(3)]
        self.rows[0].update(selected=True, visual_estimate="yes", score=.99)
        self.rows[2]["selected"] = True
        self.queue = pr.manifest(self.rows, "experiment")
        self.records = [dict(id=row["id"], index=i, events=[]) for i, row in enumerate(self.rows, 1)]
        self.records[0]["events"] = [
            dict(time_s=1, action="reception", result="positive", status="check", note="Unsure"),
            dict(time_s=6, action="attack", result="kill", status="likely", note="</script><img src=x>"),
        ]

    def test_blind_split_and_complete_export(self):
        ad.prepare(self.queue, self.work, 2)
        self.assertIn("free_return", (self.work / "scouting.md").read_text())
        task = pr.read(self.work / "part-001/clips.json")
        self.assertEqual(len(task["cards"]), 2)
        self.assertEqual(set(task["cards"][0]), {"id", "index", "start_s", "end_s"})
        self.assertEqual(pr.read(self.work / "part-002/clips.json")["cards"][0]["index"], 3)
        with self.assertRaises(FileExistsError):
            ad.prepare(self.queue, self.work, 2)
        ad.write(self.work / "part-001/events.json", self.records[:2][::-1])
        with self.assertRaisesRegex(ValueError, "unfinished"):
            ad.report(self.queue, self.work, self.output, 1)
        self.assertFalse(self.output.exists())
        ad.write(self.work / "part-002/events.json", self.records[2:])
        with self.assertRaises(ValueError):
            ad.report(self.queue, self.work, self.output, 3)
        stats = ad.report(self.queue, self.work, self.output, 1)
        self.assertEqual(stats["review"], 2)
        self.assertEqual(stats["graded"], 1)
        self.assertEqual(stats["proposed"], 2)
        page = (self.output / "index.html").read_text()
        self.assertNotIn("</script><img", page)
        self.assertNotIn("__VOLLEYTAG_DRAFT__", page)
        self.assertNotIn('src="scouting.js"', page)
        self.assertIn('const Scouting =', page)
        self.assertIn("../source%201.mp4", page)
        self.assertFalse(pr.read(self.output / "draft.json")["confirmed"])
        with (self.output / "draft.csv").open(encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([x["status"] for x in rows], ["check", "likely"])
        self.assertEqual([x["action"] for x in rows], ["reception", "attack"])
        self.assertTrue(all(x["source"] == "ai_draft" for x in rows))
        with self.assertRaises(FileExistsError):
            ad.report(self.queue, self.work, self.output, 1)
        self.assertFalse(list(self.root.rglob("*-answers.json")))

    def test_decisions_are_not_action_labels(self):
        row = self.rows[2]
        row["player_decision"] = dict(item_id=row["id"], count_as_touch=True, include_in_reel=True,
                                      successful_save=False, contact_before_floor="unknown")
        defense = dict(time_s=23, action="defense", result="perfect", status="likely", note="Incorrect")
        self.records[2]["events"] = [defense]
        self.records[1]["events"] = [dict(defense, time_s=11)]
        report = ad.assemble(self.queue, [self.records])
        self.assertEqual(report["summary"]["graded"], 1)
        outside, player = report["items"][1:]
        self.assertTrue(outside["review"])
        self.assertEqual(outside["events"][0]["status"], "check")
        self.assertEqual(self.records[1]["events"][0]["status"], "likely")
        self.assertFalse(player["review"])
        self.assertTrue(player["selected"])
        self.assertFalse(player["player_decision"]["successful_save"])
        self.assertEqual(player["events"], [])

    def test_conflicting_predictions_are_reviewed_even_when_in_reel(self):
        row = self.rows[2]
        for touch, save, result, check in (
                (False, None, "perfect", True), (True, False, "perfect", True),
                (True, False, "in_play", True), (True, True, "error", True),
                (True, False, "error", False), (True, True, "positive", False),
                (True, False, "positive", True), (True, True, "overpass", True)):
            with self.subTest(touch=touch, save=save, result=result):
                row["player_decision"] = dict(item_id=row["id"], include_in_reel=True,
                                              count_as_touch=touch, successful_save=save)
                self.records[2]["events"] = [dict(time_s=23, action="defense", result=result,
                                                   status="likely", note="Check player decision")]
                report = ad.assemble(self.queue, [self.records])
                self.assertEqual(report["items"][2]["review"], check)
                self.assertEqual(report["summary"]["graded"], 1 if check else 2)

    def test_stale_batch_is_rejected_even_with_matching_ids(self):
        ad.prepare(self.queue, self.work, 3)
        path = self.work / "part-001/clips.json"
        ad.write(path.with_name("events.json"), self.records)
        task = pr.read(path)
        task["cards"][1]["start_s"] += 1
        path.write_text(json.dumps(task))
        with self.assertRaisesRegex(ValueError, "stale batch"):
            ad.report(self.queue, self.work, self.output, 1)
        self.assertFalse(self.output.exists())

    def test_review_windows_preserve_unmatched_rallies_and_group_multiple_doubts(self):
        self.records[0]["events"][1]["status"] = "check"
        report = ad.assemble(self.queue, [self.records])
        windows = ad.review_windows(report)
        self.assertEqual([(w["index"], w["window_start_s"], w["window_end_s"]) for w in windows],
                         [(1, 0, 7), (3, 20, 27)])
        self.records[0]["events"] = [dict(self.records[0]["events"][0], time_s=5)]
        windows = ad.review_windows(ad.assemble(self.queue, [self.records]))
        self.assertEqual(windows[0]["window_start_s"], 2)

    def test_invalid_predictions_and_sources(self):
        for fields in (dict(set=3), dict(split="test"), dict(mode="audit"), dict(frozen_tests_used=True)):
            with self.assertRaises(ValueError):
                ad.blind(dict(self.queue, **fields))
        with self.assertRaises(ValueError):
            ad.prepare(self.queue, Path("public"), 1)
        for records in (self.records[:2], self.records + self.records,
                        [dict(self.records[0], index=2), *self.records[1:]]):
            with self.assertRaises(ValueError):
                ad.assemble(self.queue, [records])
        first, second = self.records[0]["events"]
        for changes in (dict(time_s=7), dict(time_s=True), dict(time_s=float("nan")), dict(note=""),
                        dict(action="serve"), dict(status="confirmed"), dict(result=None), dict(time_s=1)):
            self.records[0]["events"] = [first, dict(second, **changes)]
            with self.assertRaises(ValueError):
                ad.assemble(self.queue, [self.records])
        self.rows[0]["window_start_s"] = .9
        with self.assertRaises(ValueError):
            ad.blind(self.queue)

    def test_timing_pairs_are_one_to_one_before_comparing_action_and_grade(self):
        events = self.records[0]["events"]
        events.insert(1, dict(events[1], time_s=1.1))
        draft = dict(ad.assemble(self.queue, [self.records]), set=1)
        video = draft["video"]
        clip = dict(video=video, start_s=0, end_s=30, proposals=dict(ball=[], uniform=[]))
        items = [dict(id=str(i), source=0, event_id=i, video=video, action="attack", approx_time_s=t,
                      window_start_s=t - 1, window_end_s=t + 1) for i, t in enumerate([1, 6, 12, 14])]
        queue = dict(kind="volleytag.exact-contact-queue", clips=[clip], items=items)
        answers = {r["id"]: dict(item_id=r["id"], decision="contact", exact_contact_time_s=t)
                   for r, t in zip(items, [1, 6.5, 12, 14])}
        answers["3"].update(decision="offscreen_contact", exact_contact_time_s=None)
        backup = dict(player=51, events=[dict(id=r["event_id"], set=1, timestamp=r["approx_time_s"],
                                             action="attack", result="kill") for r in items])
        self.assertEqual(evaluation.compare(draft, queue, answers, backup),
                         dict(timed=3, omitted={"offscreen_contact": 1}, proposed=3, matched=2,
                              same_action=1, same_result=1, likely_matched=1, likely_correct=1,
                              unmatched_proposals=1))
        with self.assertRaises(ValueError):
            evaluation.compare(dict(draft, set=3), queue, answers, backup)
        backup["events"][0]["timestamp"] += 1
        with self.assertRaisesRegex(ValueError, "journal"):
            evaluation.compare(draft, queue, answers, backup)


if __name__ == "__main__":
    unittest.main()
