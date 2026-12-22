import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import player51_shoe_net as net

try:
    import cv2
    import numpy as np
    import torch
except ImportError:
    have_vision = False
else:
    have_vision = True
    import train_player51_shoe_net as training


class InferenceContract(unittest.TestCase):
    def test_only_footwear_score_changes(self):
        rows = [dict(box=[10, 4, 33, 75], direct_confidence=.7, shoe=0., track_id=17),
                dict(box=[50, 8, 60, 82], direct_confidence=0., shoe=.9, track_id=3)]
        with patch.object(net, "patch", side_effect=["a", "b"]), \
                patch.object(net, "predict", return_value=[.83, .11]) as predict:
            result = net.rescore("cnn", object(), rows)
        predict.assert_called_once_with("cnn", ["a", "b"])
        self.assertEqual(result, [dict(rows[0], shoe=.83), dict(rows[1], shoe=.11)])
        self.assertEqual([r["shoe"] for r in rows], [0., .9])


@unittest.skipUnless(have_vision, "requires local vision dependencies")
class FootwearTests(unittest.TestCase):
    def test_crop_excludes_jersey_and_checks_bounds(self):
        a = np.zeros((120, 110, 3), dtype=np.uint8)
        b = a.copy()
        b[:65] = 220
        box = [0, 0, 42, 100]
        self.assertTrue(np.array_equal(net.patch(a, box), net.patch(b, box)))
        b[94:101, 10:25] = [100, 140, 230]
        self.assertFalse(np.array_equal(net.patch(a, box), net.patch(b, box)))
        self.assertEqual(net.patch(a, [99, 80, 110, 120]).shape, (20, 40, 3))
        for bad in ([2, 0, 1, 4], [0, 0, 111, 121], [0, 1, 2, float("nan")]):
            with self.assertRaises(ValueError):
                net.patch(a, bad)

    def test_reject_bad_split_or_missing_class(self):
        data = dict(x=np.zeros((4, 20, 40, 3), dtype=np.uint8),
                    y=np.array([0, 1, 0, 1]), validation=np.array([False]*2+[True]*2),
                    time_s=np.array([1., 1., 10., 10.]), source=np.zeros(4))
        training.validate(data)
        for override in (dict(time_s=np.array([1., 1., 7., 8.])), dict(y=np.array([1, 1, 0, 1])),
                         dict(y=np.array([0, 1, 2, 0])), dict(source=np.array([0, 0, 1, 1]))):
            with self.assertRaises(ValueError):
                training.validate(dict(data, **override))

    def test_manifest_rejects_repeated_images_and_frozen_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"manifest.json"
            cv2.imwrite(str(path.parent/"one.png"), np.zeros((40, 40, 3), dtype=np.uint8))
            row = dict(image="one.png", sequence=0, time_s=0, split="train",
                       samples=[dict(box=[2, 0, 30, 40], label=1)])
            for rows in ([row, dict(row, time_s=20, split="validation")],
                         [dict(row, frozen_test=True)], [dict(row, split="test")]):
                path.write_text(json.dumps(rows))
                with self.assertRaises(ValueError):
                    training.prepare(path)

    def test_fit_round_trip_and_holdout(self):
        data = dict(x=np.random.default_rng(16).integers(256, size=(8, 20, 40, 3), dtype=np.uint8),
                    y=np.array([1, 0]*4), time_s=np.array([3]*4+[17]*4),
                    source=np.zeros(8), validation=np.array([False]*4+[True]*4))
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        with torch.random.fork_rng(devices=[]):
            model, meta = training.fit(data, epochs=1, seed=51, full=False)
        self.assertEqual((meta["positives"], meta["negatives"]), (2, 2))
        self.assertEqual(sum(training.validation_counts(model, data).values()), 4)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"model.pt"
            torch.save(dict(schema=net.FORMAT, weights=model.state_dict()), path)
            restored = net.load_model(path)
            self.assertFalse(restored.training)
            self.assertEqual(net.predict(restored, []), [])
            np.testing.assert_allclose(net.predict(restored, data["x"]),
                                       net.predict(model, data["x"]), atol=1e-5)
            torch.save(dict(schema="other", weights={}), path)
            with self.assertRaises(ValueError):
                net.load_model(path)
