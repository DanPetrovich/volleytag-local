"""Compare three views of the same frame with one local, single-class detector."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from route_player51_temporal import iou


WIDTHS = (960, 736, 1280)


def choose(views):
    """Only one vote per resolution, even if a view contains duplicate boxes."""
    best = None
    rank = -1
    for width in WIDTHS:
        for item in views[str(width)]:
            votes = [max((p["direct_confidence"] for p in views[str(w)]
                          if iou(item["box"], p["box"]) >= .4), default=0.)
                     for w in WIDTHS]
            # Prefer the stronger box within a cluster with identical support.
            value = sum(votes) + .1*item["direct_confidence"] + .0001*(width == 960)
            if value > rank:
                rank = value
                best = (item, votes)
    if best is None:
        return None
    item, votes = best
    if sum(votes) < .6 and not (votes[0] and any(votes[1:])):
        return None
    return item


def predict(model, frames):
    """Preserve the complete detections for repeatable comparisons without inference."""
    views = [{} for _ in frames]
    for width in WIDTHS:
        results = model.predict(frames, imgsz=width, conf=.05, device="cpu",
                                batch=len(frames), verbose=False)
        for row, result in zip(views, results, strict=True):
            boxes = result.boxes
            row[str(width)] = [
                dict(box=b, direct_confidence=c)
                for b, c in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), strict=True)
            ]
    return views


def load_detector(weights):
    if weights.suffix != ".pt" or not weights.is_file():
        raise ValueError("expected local player 51 weights")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    detector = YOLO(str(weights))
    if detector.names != {0: "danya"}:
        raise ValueError("expected the player 51 detector")
    return detector


def scan(video, weights, start, end, output):
    if output.exists():
        raise FileExistsError(output)
    if not video.is_file() or not (0 <= start < end and math.isfinite(end)):
        raise ValueError("expected local video and a valid time window")
    from extract_review_features import sampled_frames

    detector = load_detector(weights)
    ticks = list(range(math.ceil(2*(end-start))))
    rows, batch = [], []
    for tick, frame in sampled_frames(str(video), start, ticks):
        batch.append(frame)
        if len(batch) == 10 or tick == ticks[-1]:
            for views in predict(detector, batch):
                rows.append(dict(time_s=start+len(rows)/2, views=views, proposal=choose(views)))
            batch.clear()
    if len(rows) != len(ticks):
        raise RuntimeError("incomplete player scan")
    payload = dict(schema="volleytag.player51-scales.v1", video=str(video), start=start, end=end,
                   weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), rows=rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    args = parser.parse_args()
    scan(args.video, args.model, args.start, args.end, args.output)
