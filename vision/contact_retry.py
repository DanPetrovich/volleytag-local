"""Review a missed contact with a larger pose network, reusing the court observations."""

from pathlib import Path

from contact_owner import attribute, iou
from contact_pose import LimbCache
from night_tracker import WEIGHTS
from night_tracking import signature
from paired_review import digest
import player51_number as number
import player51_shoe_net as shoe
from swing_frames import load_ball_model


class Direct:
    """Adapter for the sparse, frame-aligned detections already in the first pass."""

    def __init__(self, wide):
        self.rows = iter(row["direct"] for row in wide[::4])

    def predict(self, images, **kwargs):
        for _ in images:
            boxes = next(self.rows, None)
            if boxes is None:
                raise ValueError("missing detector frame")
            yield Detection(boxes)


class Detection:
    def __init__(self, rows):
        import numpy as np
        self.boxes = self
        self.xyxy = np.array([b for b, _ in rows])
        self.conf = np.array([q for _, q in rows])


def retry(previous, frames, point, side, net, orange):
    if previous["reason"] not in ("no_limb", "identity") or previous["part"] == "foot":
        return None
    other = attribute(frames, point, side, net, orange)
    if other["player"] == "unknown":
        return None
    if previous["reason"] == "identity" and (
            other["part"] != previous["part"] or iou(previous["box"], other["box"]) < .35):
        return None
    return other


class Retry:
    def __init__(self, limbs, weights):
        self.limbs = limbs
        self.weights = weights
        self.extra = LimbCache(limbs.detector)
        self.extra.version = signature([limbs.version, digest(weights), digest(Path(__file__))])
        self.model = self.readers = None

    def scan(self, video, lock, item, point, wide):
        if not self.extra.detector.cached_only:
            if self.model is None:
                self.model = load_ball_model(self.weights)
                self.readers = (self.limbs.models[2:] if self.limbs.models else
                                (number.load_model(WEIGHTS[3]), shoe.load_model(WEIGHTS[2])))
            self.extra.models = (self.model, Direct(wide), *self.readers)
        poses = self.extra.scan(video, lock, item, point)
        if [(r["t"], r["direct"]) for r in poses] != [(r["t"], r["direct"]) for r in wide]:
            raise ValueError("mismatched second-pass frames")
        return poses
