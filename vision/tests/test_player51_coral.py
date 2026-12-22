from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import player51_coral as coral


class CoralCue(unittest.TestCase):
    def setUp(self):
        self.direct = dict(box=[0, 0, 50, 100], direct_confidence=.35, source="direct")
        self.cue = dict(box=[300, 0, 350, 100], direct_confidence=0, source="generic")

    def test_explicit_side_required(self):
        with self.assertRaises(ValueError):
            coral.choose(None, [], "unknown")

    def test_color_does_not_remove_direct_or_override_strong(self):
        with patch.object(coral, "fraction", return_value=.2):
            rows = [self.direct, self.cue]
            self.assertIs(coral.choose(None, rows, "far")[0], self.cue)
            self.assertIs(coral.choose(None, [self.direct], "near")[0], self.direct)
            self.direct["direct_confidence"] = .4
            self.assertIs(coral.choose(None, rows, "far")[0], self.direct)

    def test_close_color_votes_abstain(self):
        with patch.object(coral, "fraction", side_effect=[.10, .05]):
            self.assertEqual(coral.choose(None, [self.cue, self.cue.copy()], "far"),
                             (None, None))

    def test_coral_on_dark_kit(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("local image test requires numpy")
        frame = np.zeros((200, 320, 3), dtype="uint8")
        frame[90:100, 120:150] = [115, 128, 225]
        self.assertGreater(coral.fraction(frame, [120, 45, 150, 100], "far"), .1)
        frame[45:80] = 224
        self.assertEqual(coral.fraction(frame, [120, 45, 150, 100], "far"), 0.)
