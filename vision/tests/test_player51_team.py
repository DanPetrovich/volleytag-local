import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import player51_shoe_net as net
import player51_shoes as shoes
import player51_team as team


def candidate(x=50, bottom=150, direct=0.):
    return dict(box=[x-20, bottom-100, x+20, bottom], shoe=.9,
                direct_confidence=direct, source="both" if direct else "generic")


class TeamBeforeShoes(unittest.TestCase):
    def test_sloping_line_uses_feet_at_player_x_and_supports_reversed_order(self):
        for line in [(50, 120, 350, 180), (350, 180, 50, 120)]:
            left, right = candidate(), candidate(350)
            for side, expected in [("near", [left]), ("far", [right])]:
                self.assertEqual(team.filter_team(None, [left, right], side, line=line), expected)
            # At the boundary, either side can still be correct.
            for bottom in (140, 150, 160):
                for side in ("near", "far"):
                    self.assertFalse(team.other_half(candidate(200, bottom)["box"], side, line))

    def test_invalid_floor_points(self):
        for line in [(0, 0), (0, 0, 1, 200), (0, 1, 600, 1), (-1, 0, 400, 0),
                     (10, 250, 400, 201), (0, 10, 400, float("nan"))]:
            with self.assertRaises(ValueError):
                team.validate_line(line, 400, 200)

    def test_calibration_uses_named_corners_and_original_aspect_ratio(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"court.json"
            data = dict(kind="volleytag.court-calibration", schema_version=1,
                        court_side="far", image_size=[200, 150],
                        corner_order=["baseline_left", "net_right", "net_left"],
                        corners=[[0, 145], [180, 80], [25, 50]])
            path.write_text(json.dumps(data))
            self.assertEqual(team.calibration_line(path, 400, 300), (50, 100, 360, 160))
            with self.assertRaises(ValueError):
                team.calibration_line(path, 400, 200)
            data["corner_order"][2] = "baseline_right"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                team.calibration_line(path, 400, 300)

    def test_shirt_conflict_is_optional_and_does_not_require_a_stripe(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("local image test requires numpy")
        box = candidate()
        for bgr, keep in [((35, 40, 35), True), ((45, 80, 46), True),
                          ((180, 100, 68), False), ((60, 160, 62), False),
                          ((60, 65, 165), False), ((188, 180, 163), False)]:
            frame = np.full((200, 150, 3), bgr, dtype="uint8")
            self.assertEqual(team.filter_team(frame, [box], "far"), [box])
            self.assertEqual(bool(team.filter_team(frame, [box], "far", dark_green_kit=True)), keep)
        frame[:, :50] = 28
        self.assertFalse(team.incompatible_shirt(frame, box["box"]))

    def test_reset_support_and_phases_across_side_switches(self):
        groups = [[candidate()] for _ in range(5)]
        pairs = list(shoes.track_segments([0., .1, .2, .3, .4], groups, [.2, .3]))
        self.assertEqual([r["votes"] for r, _ in pairs], [2, 2, 1, 2, 2])
        self.assertEqual([phase for _, phase in pairs],
                         ["acquired", "checked", "tentative", "acquired", "checked"])

    def test_reject_ambiguous_setup(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, cv2=Mock()):
            output = Path(folder)/"out.csv"
            for switches in [[0], [-4], [3, 3], [3, 2], [float("inf")]]:
                with self.assertRaisesRegex(ValueError, "switch times"):
                    shoes.scan(None, {}, "near", output, switches=switches)
            with self.assertRaisesRegex(ValueError, "only one"):
                shoes.scan(None, {}, "far", output, net_floor=[10, 20, 200, 100],
                           court_calibration=Path("court.json"))

    def test_filter_before_cnn_and_keep_v9_even_if_opposite_side(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, cv2=Mock()):
            video, output = Path(folder)/"a.mp4", Path(folder)/"out.csv"
            video.touch()
            sys.modules["cv2"].VideoCapture.return_value.read.return_value = (
                True, Mock(shape=(300, 400, 3)))
            direct, far = candidate(bottom=180, direct=.8), candidate(300, bottom=120)
            data = dict(schema="volleytag.dense-fused-candidates.v1", video=str(video),
                        times=[1., 2., 3., 4.], candidate_sets=[[direct, far]]*4)
            before = json.dumps(data)
            with patch.object(shoes, "observe", side_effect=lambda frame, c, side: c) as observed, \
                    patch.object(net, "load_model"), \
                    patch.object(net, "rescore", side_effect=lambda model, frame, group: group) as cnn:
                shoes.scan(video, data, "near", output, shoe_model="local",
                           net_floor=(0, 150, 400, 150), switches=[2., 4.])
            self.assertEqual([c.args[2] for c in observed.call_args_list[::2]],
                             ["near", "far", "far", "near"])
            self.assertEqual([c.args[2] for c in cnn.call_args_list],
                             [[direct], [far], [far], [direct]])
            self.assertEqual(before, json.dumps(data))
            with output.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r["direct_x1"] for r in rows], ["30"]*4)
            self.assertEqual([r["track_x1"] for r in rows], ["30", "280", "280", "30"])
