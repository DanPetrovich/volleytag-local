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

try:
    import evaluate_personal_rallies as ev
except ModuleNotFoundError as e:
    if e.name not in {"numpy", "sklearn"}:
        raise
    ev = None


class ExportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.root = Path("vision/runs/demo")
        self.root.mkdir(parents=True)
        self.queue = self.root / "audit.json"
        self.output = self.root / "mine.mp4"
        self.rows = []
        for i in range(5):
            video = self.root / f"game {i}.mp4"
            video.touch()
            self.rows.append(pr.item(str(video), i, i + 2.5))
        self.queue.write_text(json.dumps(pr.manifest(self.rows, "audit")))

    def answer(self, *decisions):
        answers = {r["id"]: dict(item_id=r["id"], decision=d) for r, d in zip(self.rows, decisions)}
        (self.root / "audit-answers.json").write_text(json.dumps(dict(
            schema_version=1, kind=pr.KIND + "-results", queue=str(self.queue), answers=answers)))

    def test_only_confirmed_in_source_order(self):
        self.answer(pr.YES, pr.NO, "uncertain", "bad_window", pr.YES)
        items = reel.confirmed(self.queue)
        self.assertEqual(items, [self.rows[0], self.rows[4]])
        cmd = reel.command(items, self.output)
        self.assertEqual([cmd[i+1] for i, flag in enumerate(cmd) if flag == "-i"],
                         [r["video"] for r in items])
        self.assertEqual([cmd[i+1] for i, flag in enumerate(cmd) if flag == "-ss"], ["0", "4"])
        self.assertIn("concat=n=2:v=1:a=1", cmd[cmd.index("-filter_complex")+1])

    def test_append_completed_reviews_only_once(self):
        self.answer(pr.YES, pr.NO, pr.NO, pr.NO, pr.NO)
        second = self.root / "more.json"
        second.write_text(json.dumps(pr.manifest([self.rows[1]], "audit")))
        key = self.rows[1]["id"]
        (self.root / "more-answers.json").write_text(json.dumps(dict(
            schema_version=1, kind=pr.KIND + "-results", queue=str(second),
            answers={key: dict(item_id=key, decision=pr.YES)})))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            reel.export(self.queue, self.output, [self.queue])
        with patch.object(reel.subprocess, "run", side_effect=lambda cmd, check: Path(cmd[-1]).touch()) as run:
            self.assertEqual(reel.export(self.queue, self.output, [second]), dict(cards=2, seconds=5))
            cmd = run.call_args.args[0]
            self.assertEqual([cmd[i+1] for i, flag in enumerate(cmd) if flag == "-i"],
                             [r["video"] for r in self.rows[:2]])

    def test_no_partial_or_destructive_writes(self):
        self.answer(pr.YES)
        with self.assertRaisesRegex(ValueError, "complete"):
            reel.export(self.queue, self.output)
        self.answer(*[pr.NO] * 5)
        with self.assertRaisesRegex(ValueError, "no confirmed"):
            reel.export(self.queue, self.output)
        self.answer(*[pr.YES] * 5)
        with self.assertRaises(ValueError):
            reel.export(self.queue, Path("public.mp4"))
        with patch.object(reel.subprocess, "run", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            reel.export(self.queue, self.output)
        self.assertFalse(self.output.exists())
        with patch.object(reel.subprocess, "run", side_effect=lambda cmd, check: Path(cmd[-1]).touch()):
            self.assertEqual(reel.export(self.queue, self.output), dict(cards=5, seconds=12.5))
        with self.assertRaises(FileExistsError):
            reel.export(self.queue, self.output)


@unittest.skipIf(ev is None, "needs vision dependencies")
class EvaluationTest(unittest.TestCase):
    def test_external_clip_cannot_train_on_its_answers(self):
        source = "vision/runs/demo/game.mp4"
        row = pr.item(source, 1, 8, start_s=2, end_s=6)
        reference = [pr.item("train", 1, 8)]
        groups = [ev.describe("train", [(1, 8)], {})]
        hints = dict(video=source, start_s=0, end_s=10, candidates=[dict(start_s=2, end_s=6)])
        audit = pr.manifest([row], "audit")
        labels = {row["id"]: dict(decision=pr.YES)}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for name, value in (("q", audit), ("q-answers", dict(answers=labels)), ("h", hints)):
                (p / (name + ".json")).write_text(json.dumps(value))
            paths = [p / "q.json", p / "h.json", p / "b.npz", p / "p.npz"]
            paths[-1].touch()
            with patch.object(pr, "report", return_value={"pending": 0}), \
                    patch.object(pr, "observations", return_value=("model", {})), \
                    patch.object(ev, "fit") as fit:
                fit.return_value.predict_proba.return_value = ev.np.array([[.25, .75]])
                held, truth, answers = ev.external_clip(paths, None, groups, reference, {})
                fit.assert_called_once_with(groups[0], reference, {})
                self.assertEqual(held[0][0]["logistic"], .75)
                self.assertEqual(truth, [row])
                self.assertEqual(answers, labels)
                for bad in [dict(split="test"), dict(frozen_tests_used=True), dict(set=3),
                            dict(video="train"), dict(end_s=4)]:
                    paths[1].write_text(json.dumps(dict(hints, **bad)))
                    with self.assertRaisesRegex(ValueError, "new non-frozen"):
                        ev.external_clip(paths, None, groups, reference, {})

    def test_overhead_ball_and_stationary_distractor(self):
        near = ([.8, .5, .5, .1, .2], [.9, .5, .32])
        far = (near[0], [.9, .85, .32])
        score, vector = ev.reach({0: near}, 6)
        self.assertEqual(len(vector), 7)
        self.assertGreater(score, ev.reach({0: far}, 6)[0])
        self.assertGreater(score, ev.reach({0: near, .5: near, 1: near}, 6)[0])
        self.assertEqual(ev.reach({}, 6)[1][1:], [0.] * 6)

    def test_holdout_labels_cannot_change_own_scores(self):
        groups, truth, answers = [], [], {}
        for v in ("a", "b", "c"):
            spans = [(0, 3), (4, 8), (9, 15), (16, 20)]
            groups.append(ev.describe(v, spans, {}))
            for (a, b), choice in zip(spans, (pr.NO, pr.YES, "uncertain", "bad_window")):
                row = pr.item(v, a, b, start_s=a, end_s=b)
                truth.append(row)
                answers[row["id"]] = dict(decision=choice)
        ev.rank(groups, truth, answers)
        original = [r["logistic"] for r in groups[0]]
        for r in truth[:4]:
            answers[r["id"]] = dict(decision=pr.NO)
        ev.rank(groups, truth, answers)
        self.assertEqual(original, [r["logistic"] for r in groups[0]])
        self.assertGreater(original[1], original[0])
        numbers = ev.measure(groups, truth, answers, 2 / 3)
        self.assertEqual(numbers["all"]["cards"], 12)
        self.assertEqual(numbers["logistic"]["cards"], 9)
        with self.assertRaisesRegex(ValueError, "separate"):
            ev.rank(groups + [groups[0]], truth, answers)
        with self.assertRaisesRegex(ValueError, "both classes"):
            ev.fit(groups[0], truth, answers)


if __name__ == "__main__":
    unittest.main()
