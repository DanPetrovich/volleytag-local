"""Local contact evidence for a fixed player track. This module does not select rallies."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile


def movie_clock(video):
    """CFR source seconds relative to the container, including the first video PTS."""
    from fractions import Fraction

    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=start_time,r_frame_rate,avg_frame_rate:format=start_time", "-of", "json", str(video)
    ]))
    stream = info["streams"][0]
    fps = float(Fraction(stream["r_frame_rate"]))
    if not 20 <= fps <= 60 or abs(float(Fraction(stream["avg_frame_rate"])) - fps) > .01:
        raise ValueError("constant frame rate between 20 and 60 required")
    return fps, float(stream["start_time"]) - float(info["format"]["start_time"])


def atomic_json(path, value):
    f = NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8")
    tmp = Path(f.name)
    try:
        with f:
            json.dump(value, f, allow_nan=False, ensure_ascii=False)
            f.write("\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class Extractor:
    """Decode a local window once. Cache only boxes, wrist landmarks and timestamps."""

    def __init__(self, video, ball_weights, pose_weights, cache):
        import cv2
        self.fps, self.offset = movie_clock(video)
        self.capture = cv2.VideoCapture(str(video))
        if not self.capture.isOpened():
            raise ValueError("video open failed")
        self.paths = [ball_weights, pose_weights]
        self.models = {}
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.version = ["contact-1", self.fps, self.offset, [
            (str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns)
            for path in (video, ball_weights, pose_weights)
        ]]

    def predict(self, model, frames):
        if model not in self.models:
            os.environ["YOLO_OFFLINE"] = "true"
            os.environ["YOLO_AUTOINSTALL"] = "false"
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(3)
            self.models[model] = YOLO(str(self.paths[model]))
        return self.models[model].predict(
            frames, device="cpu", imgsz=640, batch=len(frames), rect=True,
            conf=.045 if model == 0 else .18, verbose=False, classes=[0],
        )

    def window(self, t, box, block):
        import cv2
        data = [self.version, t, box, block]
        token = hashlib.sha256(json.dumps(data, allow_nan=False).encode()).hexdigest()
        path = self.cache / (token + ".json")
        if path.is_file():
            return json.loads(path.read_text())
        x1, y1, x2, y2 = box
        side = max(440, round((y2 - y1) * 3.5))
        cap = self.capture
        w, h = int(cap.get(3)), int(cap.get(4))
        left = max(0, min(w - side, round((x1 + x2 - side) / 2)))
        top = max(0, min(h - side, round((y1 + y2 - side) / 2)))
        center = round((t - self.offset) * self.fps)
        skip = max(1, round(self.fps / 25))
        radius = round(self.fps * .64 / skip)
        first = max(0, center - radius * skip)
        last = min(int(cap.get(7)) - 1, center + radius * skip)
        if last < first or not cap.set(1, first) or abs(cap.get(1) - first) > .5:
            raise ValueError("cannot seek to window")
        samples, frames = [], []
        for i in range(first, last + 1):
            if not cap.grab():
                raise ValueError("cannot read frame")
            if (i - center) % skip:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("cannot decode frame")
            samples.append(dict(t=round(self.offset + i/self.fps, 6), balls=[], people=[]))
            frames.append(frame[top:top+side, left:left+side].copy())
        for begin in range(0, len(frames), 10):
            batch = frames[begin:begin+10]
            outputs = samples[begin:begin+10]
            for sample, result in zip(outputs, self.predict(0, batch), strict=True):
                for (x, y, w, h), conf in zip(result.boxes.xywh.tolist(), result.boxes.conf.tolist()):
                    sample["balls"].append([x+left, y+top, max(w, h), conf])
            if not block:
                continue
            for sample, result in zip(outputs, self.predict(1, batch), strict=True):
                for rect, points in zip(result.boxes.xyxy.tolist(), result.keypoints.data.tolist()):
                    # Body center, elbows and wrists. Pose confidence is kept separately for each point.
                    xy = [v + (top if i % 2 else left) for i, v in enumerate(rect)]
                    joints = [[x+left, y+top, c] for x, y, c in points[5:11]]
                    sample["people"].append(dict(box=xy, joints=joints))
        atomic_json(path, samples)
        return samples


def wrist_support(person, x, y, diameter):
    """Approximate palm beyond each lifted wrist using the forearm direction."""
    p = person["joints"]
    height = person["box"][3] - person["box"][1]
    result = 0.
    for shoulder, elbow, wrist in zip(p[:2], p[2:4], p[4:]):
        if wrist[2] < .25 or wrist[1] > shoulder[1] + .02*height:
            continue
        extension = .32 if elbow[2] >= .25 else 0
        px = wrist[0] + extension*(wrist[0]-elbow[0])
        py = wrist[1] + extension*(wrist[1]-elbow[1])
        distance = math.hypot(x-px, y-py)
        sigma = .55*diameter + .055*height
        result = max(result, math.exp(-.5*(distance/max(1., sigma))**2) * math.sqrt(wrist[2]))
    return result


def association(box, person):
    x, y, w, h = box
    a, b, c, d = person["box"]
    # Arms change the top edge of the box much more than the feet.
    return math.hypot((x+w-a-c)*.5, (h-d)*.75) / max(1., h-y)


def at_time(samples, t, box):
    if not samples:
        return box
    nearest = min(samples, key=lambda row: abs(t-row["t"]))
    return nearest["box"] if abs(nearest["t"]-t) < .32 else None


def hands(samples, index, box, track, x, y, diameter):
    own = other = 0.
    found = False
    for j in range(max(0, round(index)-1), min(len(samples), round(index)+2)):
        row = samples[j]
        current = at_time(track, row["t"], box)
        if current is None or not row["people"]:
            continue
        people = sorted(row["people"], key=lambda person: association(current, person))
        match = association(current, people[0])
        if match > .45:
            continue
        found = True
        own = max(own, wrist_support(people[0], x, y, diameter) * math.exp(-2*match**2))
        for person in people[1:]:
            other = max(other, wrist_support(person, x, y, diameter))
    return own, other, found


def impacts(samples, t, box, block=False, track=()):
    """Fit connected incoming and outgoing paths instead of relying on one frame."""
    if len(samples) < 6:
        return []
    import numpy as np
    dt = (samples[-1]["t"]-samples[0]["t"])/(len(samples)-1)
    x1, y1, x2, y2 = box
    height = y2-y1
    cx = (x1+x2)/2
    observations = []
    for i, row in enumerate(samples):
        valid = [b for b in row["balls"] if .028*height <= b[2] <= .42*height and b[3] >= .10]
        if valid:
            observations.append([i, *max(valid, key=lambda b: b[3])])
    if len(observations) < 5:
        return []
    obs = np.array(observations)
    events = []
    for tick in range(4, 2*len(samples)-4):
        k = tick/2
        seconds = samples[0]["t"] + dt*k
        if abs(seconds-t) > .49:
            continue
        near = obs[np.abs(obs[:, 0]-k) <= 4.5]
        if len(near) < 5:
            continue
        ix = near[:, 0]-k
        if (sum(ix < 0) < 2 or sum(ix > 0) < 2 or np.min(abs(ix)) > 1.5):
            continue
        design = np.column_stack([np.ones(len(ix)), np.minimum(ix, 0), np.maximum(ix, 0)])
        weights = np.sqrt(near[:, 4]/(1 + .08*ix**2))[:, None]
        fit = np.linalg.lstsq(design*weights, near[:, 1:3]*weights, rcond=None)[0]
        x, y = fit[0].tolist()
        if abs(x-cx) > .95*height or not y1-.85*height <= y <= y2+.08*height:
            continue
        diameter = float(np.median(near[:, 3]))
        error = float(np.sqrt(np.mean(((design@fit-near[:, 1:3])*weights)**2)))/diameter
        delta = float(np.linalg.norm(fit[2]-fit[1]))/diameter
        if delta < .40 or error > .42:
            continue
        lateral = (x-cx)/height
        support = math.exp(-.5*((seconds-t)/.255)**2 - 1.5*lateral**2)
        reliability = min(1., len(ix)/7) * min(1., float(np.mean(near[:, 4]))/.50)
        bend = min(1., delta/1.1) * math.exp(-10*error**2) * reliability
        event = dict(t=round(seconds, 5), x=round(x, 2), y=round(y, 2),
                     change=round(delta, 3), fit=round(error, 3), score=round(bend*support, 5))
        if block:
            own, other, found = hands(samples, k, box, track, x, y, diameter)
            hand = own * (1 - .5*other)
            event.update(hand=round(own, 3), rival=round(other, 3), pose=found,
                         priority=round(hand*math.sqrt(bend*support), 5))
        events.append(event)
    return events


def estimate(samples, t, box, block=False, track=()):
    candidates = impacts(samples, t, box, block, track)
    best = max(candidates, key=lambda e: e["score"] + e.get("priority", 0), default=None)
    timed = best is not None and best["score"] >= .24
    result = dict(time_s=best["t"] if timed else t, refined=timed, evidence=best)
    if block:
        # Use the same change of direction for attribution and clock refinement.
        score = best["priority"] if timed else 0.
        result.update(block_score=score, block_hint="priority" if score >= .30 else "review")
    return result
