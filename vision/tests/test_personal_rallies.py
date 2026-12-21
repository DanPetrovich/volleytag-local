import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import personal_rallies as pr

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


def interval(left, right):
    return dict(start_s=left, end_s=right)


class PersonalRallyTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.root = Path("vision/runs/demo")
        self.root.mkdir(parents=True)
        self.video = self.root / "source.mp4"
        self.video.touch()

    def save(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data))
        return path

    def test_padding_is_split_at_the_midpoint_with_no_duplicate_frames(self):
        rows = [interval(0, 6), interval(8, 15), interval(14, 20), interval(26, 30)]
        self.assertEqual(pr.windows(rows, 0, 30), [(0, 7), (7, 14.5), (14.5, 22), (24, 30)])
        for bad in (interval(0, 8), interval(2, 4), interval(7, 31), interval(9, float("nan"))):
            with self.assertRaises(ValueError):
                pr.windows([rows[0], bad], 0, 30)

    def test_audit_shows_even_short_points_without_touch_suggestions(self):
        q = dict(kind="volleytag.rally-interval-timeline-review-queue", split="train",
                 frozen_tests_used=False, video=str(self.video), start_s=0, end_s=20)
        src = self.save("q.json", q)
        rows = [dict(interval(a, b), id=str(a), start_confidence="inferred", end_confidence="exact",
                     clipped=a == 0) for a, b in [(0, 3), (6, 8), (9, 18)]]
        a = dict(kind="volleytag.rally-interval-timeline-results", split="train", queue=str(src),
                 frozen_tests_used=False, rallies=rows, audit_answers={r["id"]: dict(decision="correct")
                                                                      for r in rows})
        dest = self.save("a.json", a)
        queue = pr.audit([(src, dest)])
        self.assertEqual(queue["mode"], "audit")
        x, y = queue["items"]
        self.assertFalse(x["selected"] or y["selected"])
        self.assertEqual((x["start_s"], x["end_s"]), (6, 8))
        self.assertEqual((x["window_end_s"], y["window_start_s"]), (8.5, 8.5))
        self.assertNotEqual(x["id"], y["id"])
        for update in (dict(frozen_tests_used=True), dict(split="frozen_eval"), dict(audit_answers={})):
            with self.assertRaises(ValueError):
                pr.audit([(src, self.save("bad.json", dict(a, **update)))])

    def test_partial_and_uncertain_responses_are_not_negatives(self):
        rows = [pr.item(str(self.video), t, t + 1) for t in range(5)]
        for row in rows[:4]:
            row["selected"] = True
        path = self.save("review.json", pr.manifest(rows, "experiment"))
        result = dict(kind=pr.KIND + "-results", schema_version=1, queue=str(path), answers={})
        for i, decision in enumerate([pr.YES, pr.NO, "uncertain", "bad_window", pr.YES]):
            uid = rows[i]["id"]
            result["answers"][uid] = dict(item_id=uid, decision=decision)
            self.save("review-answers.json", result)
            stats = pr.report(path)
            self.assertEqual(stats["pending"], 4 - i)
            if i < 4:
                self.assertNotIn("confirmed_cards_retained", stats)
        self.assertEqual(stats["confirmed_cards_retained"], .5)
        self.assertEqual(stats["share_touch_among_definite_selected"], .5)
        for change in (dict(queue="wrong"), dict(answers={"wrong": {}})):
            self.save("review-answers.json", dict(result, **change))
            with self.assertRaises(ValueError):
                pr.report(path)

    def test_refuse_overwrite_and_unsafe_input_before_inference(self):
        self.save("new-answers.json", {})
        with patch.object(sys, "argv", ["build", "predict", "--clip", "q", "x", "y",
                                        "--output", str(self.root / "new.json")]), \
                patch("sys.stderr"), self.assertRaises(SystemExit):
            pr.main()
        for metadata in [dict(split="frozen_eval"), dict(frozen_tests_used=True), dict(set=3)]:
            with self.assertRaises(ValueError):
                pr.predict([(self.save("h.json", metadata), None, None)])
        with self.assertRaises(ValueError):
            pr.local(Path("outside.json"))

    def test_compare_counts_missing_short_rallies_and_excludes_partial_or_mixed_cards(self):
        video = str(self.video)
        reference = [pr.item(video, t, t + 2, **interval(t, t + 2)) for t in (1, 5, 9, 15, 20, 33)]
        audit = self.save("blind.json", pr.manifest(reference, "audit"))
        decisions = (pr.YES, pr.NO, pr.YES, pr.YES, pr.NO, pr.YES)
        result = dict(kind=pr.KIND + "-results", schema_version=1, queue=str(audit), answers={})
        cards = [pr.item(video, a, b) for a, b in [(0, 3), (4, 12), (14, 16), (18, 24), (25, 26)]]
        cards[0]["selected"] = cards[1]["selected"] = True
        forecast = self.save("pred.json", pr.manifest(cards, "experiment"))
        self.save("blind-answers.json", result)
        with self.assertRaisesRegex(ValueError, "completed"):
            pr.report(audit, [forecast])
        for r, decision in zip(reference, decisions):
            result["answers"][r["id"]] = dict(item_id=r["id"], decision=decision)
        self.save("blind-answers.json", result)
        numbers = pr.report(audit, [forecast])
        self.assertEqual(numbers["answers"][pr.YES], 4)
        metrics = numbers["comparison"]
        self.assertEqual(metrics["all"]["whole_by_answer"], {pr.YES: 1, pr.NO: 1})
        self.assertEqual([metrics["all"][k] for k in ("empty", "mixed", "partial")], [1, 1, 1])
        self.assertEqual(metrics["personal"]["whole_by_answer"], {pr.YES: 1})
        self.assertEqual(metrics["longest"]["whole_by_answer"], {pr.NO: 1})
        with self.assertRaisesRegex(ValueError, "one forecast"):
            pr.report(audit, [forecast, forecast])
        cards[0]["video"] = "vision/runs/demo/other.mp4"
        other = self.save("other.json", pr.manifest(cards[:1], "experiment"))
        with self.assertRaisesRegex(ValueError, "same videos"):
            pr.report(audit, [other])

    @unittest.skipIf(np is None, "needs NumPy")
    def test_ordered_shortlist_uses_only_aligned_features(self):
        import contact_uncertainty as cu
        hints = dict(kind="volleytag.rally-assist.v1", video=str(self.video), start_s=0, end_s=30,
                     windows=[interval(0, 30)], candidates=[interval(i, i + 6) for i in [2, 12, 22]])
        src = self.save("h.json", hints)
        times = cu.grid(hints, hints)
        players = np.tile([.9, .5, .5, .08, .2], (len(times), 1))
        players[times < 10, :] = 0
        features = np.zeros((26, 89))
        features[:, 43:63] = np.tile([.8, .5, .44, .001], 5)
        ball, person = self.root / "b.npz", self.root / "p.npz"
        np.savez(ball, video=str(self.video), start_s=0, end_s=30, times=np.arange(3, 29), features=features)
        np.savez(person, video=str(self.video), ts=times, players=players, model="demo")
        rows = pr.predict([(src, ball, person)])["items"]
        self.assertEqual([x["selected"] for x in rows], [False, True, True])
        self.assertEqual([x["window_start_s"] for x in rows], [0, 10, 20])
        np.savez(person, video=str(self.video), ts=times + .5, players=players, model="demo")
        with self.assertRaisesRegex(ValueError, "stale"):
            pr.predict([(src, ball, person)])
        features[1, 43] = 0
        np.savez(ball, video=str(self.video), start_s=0, end_s=30, times=np.arange(3, 29), features=features)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            pr.predict([(src, ball, person)])


if __name__ == "__main__":
    unittest.main()
