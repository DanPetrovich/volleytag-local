import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import numpy as np
    from contact_uncertainty import add_proposals, dip_scores, grid
except ModuleNotFoundError as e:
    if e.name != "numpy":
        raise
    np = None


@unittest.skipIf(np is None, "requires NumPy")
class UncertaintyTest(unittest.TestCase):
    def setUp(self):
        self.clip = dict(video="vision/runs/demo/source.mp4", start_s=10, end_s=34,
                         proposals=dict(ball=[12., 22.], uniform=[23., 30.]))
        self.hints = dict(kind="volleytag.rally-assist.v1", video=self.clip["video"],
                          start_s=0, end_s=40, candidates=[],
                          windows=[dict(start_s=11, end_s=14), dict(start_s=22, end_s=34)])

    def test_isolated_gap_and_confidence_loss(self):
        times = np.array([0., .5, 1., 1.5, 4., 4.5])
        players = np.zeros((len(times), 5))
        players[:, 0] = [1., 1., 0., 1., 0., 0.]
        np.testing.assert_allclose(dip_scores(times, players), [0, 0, .75, 0, 0, 0])
        players[2, 1] = .7
        np.testing.assert_allclose(dip_scores(times, players), [0, 0, 1, 0, 0, 0])

    def test_grid_clipping_and_identity(self):
        times = grid(self.clip, self.hints)
        np.testing.assert_equal(times[:6], [12, 12.5, 13, 13.5, 14, 22])
        self.assertEqual(times[-1], 33.)
        with self.assertRaises(ValueError):
            grid(self.clip, dict(self.hints, video="wrong"))
        with self.assertRaises(ValueError):
            dip_scores(times, np.ones((len(times), 6)))

    def test_cache_round_trip_and_stale_timebase(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "detections.npz"
            model = Path(tmp) / "player.pt"
            model.write_bytes(b"first fixture")
            ts = grid(self.clip, self.hints)
            boxes = np.ones((len(ts), 5))
            boxes[[1, 8], 0] = 0.
            with patch("contact_uncertainty.detect", return_value=boxes) as detect, \
                    patch("pathlib.Path.is_file", return_value=True):
                add_proposals(self.clip, self.hints, cache, model)
                add_proposals(self.clip, self.hints, cache)
                self.assertEqual(detect.call_count, 1)
            self.assertEqual(self.clip["proposals"]["player_dip"], [12.5, 23.5])
            self.clip["proposals"] = dict(ball=[22.], uniform=[26.5])
            add_proposals(self.clip, self.hints, cache)
            self.assertEqual(self.clip["proposals"]["player_dip"], [12.5])
            with self.assertRaisesRegex(ValueError, "original playback grid"):
                add_proposals(dict(self.clip, start_s=11), self.hints, cache)
            with np.load(cache) as data:
                cached = dict(data)
            np.savez(cache, **dict(cached, ts=ts + .5))
            with self.assertRaisesRegex(ValueError, "stale"):
                add_proposals(self.clip, self.hints, cache)
            np.savez(cache, **cached)
            add_proposals(self.clip, self.hints, cache, model)
            model.write_bytes(b"second fixture")
            with self.assertRaisesRegex(ValueError, "stale"):
                add_proposals(self.clip, self.hints, cache, model)


if __name__ == "__main__":
    unittest.main()
