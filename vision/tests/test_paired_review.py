import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paired_review as pr
import export_paired_reel as reel


def rally(t, n, *events):
    return dict(set=1, start=t, end=t+10, before=[n, 0], after=[n+1, 0],
                scorer="team", events=list(events))


def event(t, result="positive", action="reception"):
    return dict(time_s=t, action=action, result=result, status="likely", x=1, y=2, note="Pass")


class PairedReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.root = Path("vision/runs/demo")
        self.root.mkdir(parents=True)
        self.video = self.root/"video 1.mp4"
        self.video.write_bytes(b"test")
        self.left = [rally(0, 0), rally(20, 1, event(21), event(25, "defended", "attack"))]
        self.right = [rally(0, 0), rally(20, 1, event(21.4, "perfect"))]
        self.out = self.root/"review"
        self.a = self.root/"a.json"
        self.b = self.root/"b.json"
        self.a.write_text(json.dumps(self.left))
        self.b.write_text(json.dumps(self.right))

    def test_alignment_is_monotone_and_does_not_depend_on_grade(self):
        a = [event(1), event(2, "negative"), event(6)]
        b = [event(1.95), event(8)]
        self.assertEqual(pr.align(a, b, 2), ((1, 0), (2, 1)))
        b[0]["set"] = 2
        self.assertEqual(pr.align(a, b, 2), ((2, 1),))
        self.assertEqual(pr.align([], b, 2), ())

    def test_preserve_missing_contacts_and_empty_rallies(self):
        rows = pr.compare(self.left, self.right)
        self.assertEqual(rows[0]["slots"], [])
        self.assertFalse(rows[0]["flags"])
        self.assertEqual(rows[1]["flags"], ["contact", "grade"])
        self.assertIsNone(rows[1]["slots"][1]["b"])
        self.assertEqual(pr.summary(rows)["contacts"]["rallies"], 1)
        self.assertEqual(pr.summary(rows)["review"]["rallies"], 1)

    def test_missing_serve_score_gap_and_suspicion(self):
        a = [rally(0, 0), rally(20, 2), rally(40, 3)]
        b = [rally(0, 0), rally(42, 3)]
        a[0]["review"] = True
        rows = pr.compare(a, b)
        self.assertEqual(rows[0]["flags"], ["check"])
        self.assertEqual(rows[1]["flags"], ["boundary", "gap"])
        self.assertEqual(rows[2]["flags"], ["gap"])
        self.assertEqual(len(rows), 3)
        self.assertIsNone(rows[1]["b"])

    def test_confirmed_action_with_uncertain_result_only_needs_grade_review(self):
        x = dict(event(11, None, "attack"), grade_status="check")
        a = pr.validate([rally(10, 0, x, event(14, "defended", "attack"))])
        rows = pr.compare(a, copy.deepcopy(a))
        self.assertEqual(rows[0]["flags"], ["grade"])
        self.assertEqual(pr.summary(rows)["contacts"]["rallies"], 0)
        with self.assertRaises(ValueError):
            pr.validate([rally(10, 0, dict(x,grade_status="typo"))])

    def test_grade_only_and_contact_only_have_different_costs(self):
        a = [rally(1, 0, event(2)), rally(20, 1)]
        b = [rally(1, 0, event(2, "perfect")), rally(20, 1, event(21))]
        rows = pr.compare(a, b)
        self.assertEqual(rows[0]["flags"], ["grade"])
        self.assertEqual(rows[1]["flags"], ["contact"])
        self.assertEqual(pr.summary(rows)["union"]["rallies"], 2)
        self.assertEqual(pr.summary(rows)["contacts"]["seconds"], 10)

    def test_journal_never_changes_blind_flags(self):
        rows = pr.compare(self.left, self.right)
        flags = copy.deepcopy([r["flags"] for r in rows])
        log = [dict(event(9), set=1), dict(event(26.5), set=1), dict(event(60), set=1)]
        self.assertEqual(len(pr.journal_slots(rows, log)), 1)
        self.assertEqual([r["flags"] for r in rows], flags)
        self.assertEqual(rows[0]["slots"][0]["h"]["time_s"], 9)
        self.assertEqual(rows[1]["slots"][1]["h"]["time_s"], 26.5)
        self.assertEqual(pr.summary(rows)["union"]["shared"], 1)
        first = pr.summary(rows)["agreement"]["a"]
        self.assertEqual((first["pairs"], first["strict"], first["same_type"]), (1, 1, 0))

    def test_chapter_numbers_ignore_empty_rallies_but_keep_the_original_indices(self):
        rows = pr.compare(self.left, self.right)
        labels = {"reception":{"label":"Pass", "positive":"good", "perfect":"great"},
                  "attack":{"label":"Attack", "defended":"defended"}}
        cuts = reel.chapters(rows)
        self.assertEqual(len(cuts), 1)
        self.assertEqual(cuts[0]["index"], 2)
        self.assertEqual(cuts[0]["start"], 0)
        text = reel.captions(rows[1], cuts[0], labels, "1 / 1")
        for label in ("СВЕРИТЬ", "Только ИИ 1", "Pass · good", "Pass · great", "Розыгрыш №2"):
            self.assertIn(label, text)
        self.assertEqual(reel.clock(59.999), "0:01:00.00")

    def test_both_versions_of_each_point_must_align_with_the_log(self):
        kill = event(2, "kill", "attack")
        other = event(22, "kill", "attack")
        a = [dict(rally(0, 0, kill), scorer="player"), rally(20, 1)]
        b = [rally(0, 0), dict(rally(20, 1, other), scorer="player")]
        rows = pr.compare(a, b)
        pr.journal_slots(rows, [dict(kill, set=1)])
        report = pr.summary(rows)["agreement"]
        self.assertEqual(report["a"]["points"], report["b"]["points"])
        self.assertEqual(report["a"]["same_points"], 1)
        self.assertEqual(report["b"]["same_points"], 0)

    def test_reject_invalid_trajectory_and_point_attribution(self):
        for invalid in [dict(result="kill"), dict(x=1920), dict(y=None), dict(time_s=True),
                        dict(note=" "), dict(status="ok"), dict(time_s=12), dict(result=None),
                        dict(action="serve", result="ace")]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                pr.validate([rally(0, 0, {**event(1), **invalid})])
        with self.assertRaises(ValueError):
            pr.validate([rally(0, 0), rally(5, 1)])
        with self.assertRaises(ValueError):
            pr.validate([dict(rally(0, 0), scorer="player")])
        self.assertTrue(pr.validate([rally(0, 0, dict(event(1), result=None, status="check"))]))

    def test_lock_then_render_once(self):
        with self.assertRaises(ValueError):
            pr.freeze(self.video, [self.a], [self.a], self.out)
        pr.freeze(self.video, [self.a], [self.b], self.out)
        snapshot = self.out/"forecast.json"
        sig = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        self.assertEqual(sig, (self.out/"forecast.sha256").read_text().strip())
        self.assertNotIn("journal", snapshot.read_text())
        self.assertFalse((self.out/"index.html").exists())
        with self.assertRaises(FileExistsError):
            pr.freeze(self.video, [self.a], [self.b], self.out)
        log = self.root/"log.json"
        log.write_text(json.dumps([dict(event(1), set=1)]))
        pr.render(self.out, "</script><img src=x>", log)
        html = (self.out/"index.html").read_text()
        self.assertIn("video%201.mp4",html)
        self.assertNotIn("<img src=x>",html)
        self.assertNotIn("__PAIRED_REVIEW__",html)
        self.assertNotIn('src="scouting.js"',html)
        self.assertEqual(sig, pr.digest(snapshot))
        with self.assertRaises(FileExistsError):
            pr.render(self.out, "test")

    def test_refuse_mutated_sources_and_existing_votes(self):
        pr.freeze(self.video, [self.a], [self.b], self.out)
        for f in (self.video, self.b, self.out/"forecast.json"):
            original = f.read_bytes()
            f.write_bytes(original + b" ")
            with self.assertRaises(ValueError):
                pr.render(self.out, "test")
            f.write_bytes(original)
        (self.out/"answers.json").write_text("private decisions")
        with self.assertRaises(FileExistsError):
            pr.render(self.out, "test")
        self.assertEqual((self.out/"answers.json").read_text(), "private decisions")
