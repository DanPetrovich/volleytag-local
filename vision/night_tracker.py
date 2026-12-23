"""Local CPU tracker. No access to annotations or reader decisions. One fixed-camera rally per call."""

import math
from pathlib import Path

import player51_context as context
import player51_pair as pair
import player51_return as recovery
import player51_shoes as shoes
from player51_flow import load_models
from player51_team import validate_line
from player51_trajectory import stabilize

FPS = 4
VERSION = "night-pair-v1"
WEIGHTS = ("vision/models/danya-detector-v9-keaz-best.pt", "yolo11n.pt",
           "vision/models/player51-shoes-v1.pt", "vision/models/player51-number-v1.pt")


def profile_geometry(profile, width, height, game):
    """Camera coordinates are on a 640 by 360 reference frame."""
    side = profile["sides"][str(game)]
    if side not in ("near", "far") or type(profile["orange"]) is not bool:
        raise ValueError("specify side and shoe setting")
    def scale(line):
        return validate_line([v*(height/360 if i % 2 else width/640)
                              for i, v in enumerate(line)], width, height)
    end = profile.get("ends", {}).get(side)
    return side, scale(profile["net"]), scale(end) if end else None


def load():
    import cv2
    import torch
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if not all(Path(p).is_file() for p in WEIGHTS):
        raise FileNotFoundError("missing private tracking models")
    return YOLO(WEIGHTS[0]), YOLO(WEIGHTS[1]), load_models(*WEIGHTS[2:])


def frames(video, start, end):
    """Seek once. Each timestamp is that of the source frame, not of a montage tile."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not FPS <= fps <= 120 or not 0 <= start < end:
            raise ValueError("bad video or interval")
        end = min(end, cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps)
        index = round(start*fps)
        if not cap.set(1, index) or abs(cap.get(1)-index) > 1:
            raise ValueError("cannot seek")
        for i in range(math.ceil((end-start)*FPS)):
            target = round((start+i/FPS)*fps)
            if target >= cap.get(cv2.CAP_PROP_FRAME_COUNT):
                break
            while index < target:
                if not cap.grab():
                    raise ValueError("incomplete video")
                index += 1
            ok, im = cap.read()
            if not ok:
                raise ValueError("cannot decode frame")
            yield round(index/fps, 6), im
            index += 1
    finally:
        cap.release()


def detect(imgs, models):
    from evaluate_fused_detectors import merge_candidates
    outputs = []
    for model, classes in ((models[0], None), (models[1], [0])):
        batch = model.predict(imgs, imgsz=800, rect=True, conf=.05, device="cpu",
                              verbose=False, classes=classes, batch=len(imgs))
        field = "confidence" if classes else "direct_confidence"
        outputs.append([[{"box": b, field: conf, "track_id": None} for b, conf in
                         zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), strict=True)]
                        for res in batch])
    return [merge_candidates(g, d, .5) for d, g in zip(*outputs, strict=True)]


def solve(times, groups, people, size, gray):
    """No transition or return template may cross a shot or rally boundary."""
    direct = [max((c for c in g if c["direct_confidence"] >= .05),
                  key=lambda q: q["direct_confidence"], default=None) for g in groups]
    fallback = [shoes.fuse(c, s) for c, s in zip(direct, shoes.track(times, groups), strict=True)]
    path = stabilize(times, groups, direct, fallback, reacquire=True)
    data = dict(times=times, groups=groups, trace=path, people=people, size=size, cuts=[])
    rows = context.classify(**data)
    old = recovery.recover(data, rows, gray.__getitem__)
    joint = pair.track(data, rows, old, gray.__getitem__, realign=True)
    nodes = [pair.position(r["person"]) if r["person"] else None for r in joint]
    for i, r in enumerate(joint):
        person = r["person"]
        supported = bool(person and "number" in person and not context.blocked(person)
                         and r["status"] != "review_57" and pair.supported(times, nodes, i, False))
        yield dict(t=times[i], box=person["box"] if person else None, supported=supported,
                   peer=r["peer"]["box"] if r["peer"] else None, status=r["status"])


def track(video, start, end, game, profile, models):
    import cv2
    from itertools import islice
    stream = frames(video, start, end)
    times, groups, people, gray, result = [], [], [], [], []
    previous = None
    while batch := list(islice(stream, 6)):
        candidates = detect([im for _, im in batch], models)
        for (t, im), choices in zip(batch, candidates, strict=True):
            h, w = im.shape[:2]
            side, net, back = profile_geometry(profile, w, h, game)
            small = cv2.resize(im, (48, 27), interpolation=cv2.INTER_AREA)
            if times and (cv2.absdiff(previous, small).mean() > 38 or len(times) >= 160):
                result.extend(solve(times, groups, people, (w, h), gray))
                times, groups, people, gray = [], [], [], []
            previous = small
            # A zero-valued known shoe score skips inference on archival footage.
            known = None if profile["orange"] else {tuple(c["box"]): {"shoe": 0.} for c in choices}
            group, _ = context.observations(im, choices, None, side, net, back, models[2], known)
            times.append(t)
            groups.append(group)
            people.append([c for c in choices if c["source"] in ("generic", "both")])
            gray.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    if not times:
        raise ValueError("empty tracking window")
    result.extend(solve(times, groups, people, (w, h), gray))
    return dict(width=w, height=h, samples=result)
