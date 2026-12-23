import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import player51_number as number
import player51_shoe_net as net
import player51_shoes as shoes
import train_player51_number as training


def player(x=40, digit="unknown", shoe=0., confidence=.65):
    reading = [float(name == digit) for name in number.LABELS]
    return dict(box=[x, 30, x+30, 130], direct_confidence=confidence,
                number=reading, shoe=shoe, source="generic")


def decide(groups, original=None):
    times = [.2*i for i in range(len(groups))]
    return number.decide(times, groups, 0, original, shoes.affinity)


class JerseySignals(unittest.TestCase):
    def test_confirm_on_different_frames(self):
        target = player(digit="51")
        partner = player(200, "57")
        first = [target, partner]
        second = [player(43, shoe=.91), player(205, "57")]
        self.assertEqual(decide([first, second], partner), (target, "jersey"))
        self.assertEqual(decide([first, second]), (target, "jersey"))
        self.assertEqual(decide([[player(digit="51", shoe=.97)]]), (None, "unchanged"))

    def test_repeated_number_still_needs_some_footwear_evidence(self):
        target = player(digit="51")
        self.assertIsNone(decide([[target], [player(42, "51")]])[0])
        self.assertIs(decide([[target], [player(42, "51", .10)]])[0], target)
        self.assertIsNone(decide([[target], [player(42, "57", .90)]])[0])

    def test_no_transfer_at_crossing_gap_or_one_way_link(self):
        target = player(digit="51")
        other = player(65, shoe=.8)
        self.assertIsNone(decide([[target], [other, player(15, shoe=.9)]])[0])
        self.assertIsNone(decide([[target, player(65)], [other]])[0])
        self.assertIsNone(decide([[target], [], [player(shoe=.8)]])[0])
        self.assertIsNone(number.decide([0., .7], [[target], [other]], 0, None, shoes.affinity)[0])

    def test_no_guess_between_two_matching_players(self):
        rows = [player(x, "51", .9) for x in (100, 300)]
        self.assertEqual(decide([rows, rows]), (None, "unchanged"))

    def test_side_change_breaks_support(self):
        groups = [[player(digit="51")], [player(43, shoe=.8)]]
        split = list(shoes.track_segments([0., .2], groups, [.2], direct=[None, None]))
        self.assertTrue(all(result["chosen"] is None for result, _ in split))

    def test_keep_unknown_and_protected_originals(self):
        unknown = player()
        self.assertEqual(decide([[unknown]], unknown), (unknown, "unchanged"))
        other = player(digit="57")
        self.assertEqual(decide([[other], [other]], other), (None, "different_number"))
        direct = dict(player(digit="51"), source="direct")
        self.assertEqual(decide([[other], [other]], direct), (direct, "supported"))
        weak = dict(unknown, source="direct", direct_confidence=.08)
        self.assertEqual(decide([[]], weak), (None, "unconfirmed"))

    def test_scan_only_appends_advice_and_does_not_change_track_ids(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, cv2=Mock()):
            video, out = Path(folder)/"a.mp4", Path(folder)/"out.csv"
            video.touch()
            sys.modules["cv2"].VideoCapture.return_value.read.return_value = (True, object())
            partner = dict(player(digit="57"), source="both", track_id=101)
            cache = dict(schema="volleytag.dense-fused-candidates.v1", video=str(video),
                         times=[0., .2], candidate_sets=[[partner], [partner]])
            before = json.dumps(cache)
            with self.assertRaisesRegex(ValueError, "shoe-model"):
                shoes.scan(video, cache, "far", out, number_model="local")
            with patch.object(shoes, "observe", side_effect=lambda frame, c, side: c), \
                    patch.object(net, "load_model"), patch.object(net, "rescore", side_effect=lambda m, f, g: g), \
                    patch.object(number, "load_model"), patch.object(number, "patch"), \
                    patch.object(number, "predict", return_value=[partner["number"]]*2):
                shoes.scan(video, cache, "far", out, shoe_model="shoe", number_model="jersey")
            with out.open() as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual((row["source"], row["state"], row["x1"]), ("direct", "visible", "40"))
            self.assertEqual(row["direct_x1"], "40")
            self.assertEqual(row["number_reason"], "different_number")
            self.assertEqual(row["number_review"], "1")
            self.assertEqual(row["proposed_x1"], "")
            self.assertEqual(row["original_number_57"], "1.0")
            self.assertEqual(before, json.dumps(cache))

    def test_check_development_splits_and_duplicate_crops(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("local dataset check requires numpy")
        data = dict(x=np.arange(8*36*40, dtype=np.uint8).reshape(8, 36, 40),
                    y=np.arange(8) % 4, validation=np.arange(8) >= 4, frozen_test=False,
                    time_s=np.arange(8)*10., source=np.zeros(8))
        data["x"][:, 0, 0] = np.arange(8)
        training.validate(data)
        for override in (dict(time_s=np.arange(8)), dict(y=np.zeros(8)), dict(frozen_test=True),
                         dict(source=np.arange(8)), dict(x=np.zeros_like(data["x"]))):
            with self.assertRaises(ValueError):
                training.validate(dict(data, **override))

    def test_torso_does_not_see_shoes(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("local image check requires OpenCV and numpy")
        frame = np.zeros((200, 150, 3), dtype="uint8")
        frame[115:130, 40:70] = 255
        x = number.patch(frame, player()["box"])
        self.assertEqual(x.shape, (36, 40))
        self.assertFalse(x.any())
        with self.assertRaises(ValueError):
            number.patch(frame, [-1, 0, 30, 80])
