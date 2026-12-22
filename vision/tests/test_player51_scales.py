from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from player51_scales import choose, predict


def proposal(x, score):
    return {"box": [x, 0, x+40, 100], "direct_confidence": score}


class PlayerScales(unittest.TestCase):
    def test_vote_across_scales(self):
        target = proposal(2, .5)
        views = {"960": [proposal(250, .85), proposal(0, .35)],
                 "736": [target], "1280": [proposal(4, .45)]}
        self.assertIs(choose(views), target)

    def test_duplicate_boxes_do_not_vote_twice(self):
        views = {"960": [proposal(0, .4), proposal(1, .41)], "736": [], "1280": []}
        self.assertIsNone(choose(views))
        views["736"].append(proposal(3, .1))
        self.assertIs(choose(views), views["960"][1])

    def test_missing_and_unconfirmed(self):
        views = {"960": [], "736": [], "1280": []}
        self.assertIsNone(choose(views))
        views["736"] = [proposal(40, .25)]
        views["1280"] = [proposal(41, .32)]
        self.assertIsNone(choose(views))
        views["1280"] = [proposal(41, .42)]
        self.assertIs(choose(views), views["1280"][0])

    def test_incomplete_inference_fails(self):
        class Incomplete:
            def predict(self, *args, **kwargs):
                return []

        with self.assertRaises(ValueError):
            predict(Incomplete(), [object()])
