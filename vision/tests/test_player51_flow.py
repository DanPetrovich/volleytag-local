import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate_player51_trajectory as evaluation
import player51_flow as flow


def player(x):
    return {"box": [x, 20, x+40, 120]}


class Flow(unittest.TestCase):
    def setUp(self):
        self.times = [0., .2, .4]
        self.path = [player(10), player(160), player(20)]

    def test_only_short_detours_in_one_segment(self):
        self.assertEqual(list(flow.windows(self.times, self.path, {0})), [(0, 2)])
        twice = [player(10), player(160), player(165), player(20)]
        self.assertEqual(list(flow.windows([0., .2, .4, .6], twice, set())), [(0, 3)])
        for times, path, starts in [
            (self.times, self.path, {1}), (self.times, self.path, {2}),
            (self.times, [player(10), None, player(20)], set()),
            (self.times, [player(10), player(75), player(140)], set()),
            ([0., .2, 1.], self.path, set()),
        ]:
            self.assertFalse(list(flow.windows(times, path, starts)))
        with self.assertRaises(ValueError):
            list(flow.windows([0., float("nan"), .4], self.path, set()))

    def test_two_directions_must_agree_at_the_same_time(self):
        for other in ({}, {3: player(130)}, {2: player(14)}):
            with patch.object(flow, "project", side_effect=[{2: player(14)}, other]):
                self.assertIsNone(flow.estimate([], (0, 0), [0, 2, 5], self.path))
        with patch.object(flow, "project", side_effect=[{2: player(14)}, {3: player(16)}]):
            self.assertEqual(flow.estimate([], (0, 0), [0, 2, 5], self.path), [player(15)])

    def test_identity_veto_and_temporal_support(self):
        unknown, target, rival = [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]

        def accept(shoes, numbers, local=False):
            with patch.object(flow, "shoe") as feet, patch.object(flow, "jersey") as shirts:
                feet.predict.return_value = shoes
                shirts.predict.return_value = numbers
                return flow.identity([1, 2, 3], self.path, [player(15)], (1, 2), local)

        self.assertTrue(accept([1, 0, 1, 0], [unknown]*4))
        self.assertFalse(accept([1, 0, 0, 0], [target, unknown, unknown, unknown]))
        self.assertFalse(accept([1, 0, 1, 0], [unknown]*4, local=True))
        self.assertFalse(accept([1, 1, 1, 0], [target, rival, target, unknown]))
        self.assertFalse(accept([1, 1, 1, 1], [unknown]*4))
        self.assertFalse(accept([1, 0, 1, 0], [unknown]*3 + [target]))
        self.assertTrue(accept([1, 1, 1, 0], [unknown]*3 + [target]))

    def test_no_chaining_or_mutation(self):
        cv = Mock()
        cap = cv.VideoCapture.return_value
        cap.get.return_value = 25
        path = self.path + [player(160)]
        with patch.dict(sys.modules, {"cv2": cv}), patch.object(flow, "check_window") as check:
            check.return_value = "estimated", [player(15)]
            result, status = flow.repair("input", self.times+[.6], path, set(), None)
        check.assert_called_once()
        cap.release.assert_called_once()
        self.assertEqual(status, ["untouched", "estimated", "untouched", "untouched"])
        self.assertEqual(result[1], player(15))
        self.assertEqual(path[1], player(160))

    def test_local_search_requires_several_reads_and_checks_the_final_box(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("local vision dependencies required")
        frames = [np.zeros((140, 230, 3), dtype=np.uint8)]*3
        with patch.object(flow, "shoe") as feet, patch.object(flow, "jersey") as shirts:
            shirts.predict.side_effect = lambda _, patches: [[1, 0, 0, 0]]*len(patches)
            feet.predict.side_effect = lambda _, patches: [1, 1] + [0]*(len(patches)-2)
            self.assertIsNone(flow.locate(frames, self.path, [0, 5, 10], (1, 2)))
            feet.predict.side_effect = lambda _, patches: [1]*len(patches)
            proposal = flow.locate(frames, self.path, [0, 5, 10], (1, 2))
            self.assertEqual(len(proposal), 1)
            feet.predict.side_effect = None
            feet.predict.return_value = [1, 0, 1, 0]
            self.assertFalse(flow.identity(frames, self.path, proposal, (1, 2), local=True))

    def test_csv_retains_inputs_missing_and_explicit_restarts(self):
        with tempfile.TemporaryDirectory() as folder:
            source, out = Path(folder)/"in.csv", Path(folder)/"out.csv"
            with source.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["time_s", "id", "trajectory_motion",
                                 *("trajectory_"+k for k in flow.COORDS)])
                for i, c in enumerate(self.path + [player(190), None]):
                    motion = ["start", "jump", "jump", "start", "missing"][i]
                    writer.writerow([i*.2, "004", motion, *(c["box"] if c else [""]*4)])
            result = [player(10), player(15), player(20), player(190), None]
            status = ["untouched", "estimated"] + ["untouched"]*3
            with patch.object(flow, "repair", return_value=(result, status)) as repair:
                flow.annotate(None, source, out, None)
                self.assertEqual(repair.call_args.args[3], {0, 3})
                with self.assertRaises(FileExistsError):
                    flow.annotate(None, source, out, None)
                with self.assertRaises(ValueError):
                    flow.annotate(None, out, Path(folder)/"repeat.csv", None)
            with source.open() as inp, out.open() as dst:
                rows = list(csv.DictReader(dst))
                for a, b in zip(csv.DictReader(inp), rows, strict=True):
                    self.assertEqual(a, {k: b[k] for k in a})
            self.assertEqual(rows[3]["flow_motion"], "start")
            self.assertEqual(rows[4]["flow_x1"], "")
            counts = evaluation.measure(rows, flow=True)
            self.assertEqual(counts["trajectory"]["jumps"], 2)
            self.assertEqual(counts["flow"]["jumps"], 0)
            self.assertEqual(counts["flow"]["pairs"], 2)
            rows[1].update({"flow_"+k: "" for k in flow.COORDS})
            with self.assertRaises(ValueError):
                evaluation.measure(rows, flow=True)

    def test_texture_moves_then_returns(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("local vision dependencies required")
        image = np.random.default_rng(42).integers(0, 256, (160, 240), dtype=np.uint8)
        frames = [np.roll(image, i, axis=1) for i in [0, 3, 6, 9, 6, 3, 0]]
        path = [player(50), player(160), player(50)]
        result = flow.estimate(frames, (0, 0), [0, 3, 6], path)
        self.assertAlmostEqual(result[0]["box"][0], 59., delta=.5)
        self.assertIsNone(flow.estimate([image*0]*7, (0, 0), [0, 3, 6], path))
