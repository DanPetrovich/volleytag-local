"""Private, cached court motion observations, independent of rally and score predictions."""

import subprocess
from pathlib import Path

from night_tracking import signature
from paired_review import digest, encode, number, read, save_once

RATE = 10


def regions(boxes):
    """Two separate score fields, in left-to-right order on a 1280 x 720 reference."""
    if boxes is None:
        return []
    if len(boxes) != 8 or any(type(x) is not int for x in boxes):
        raise ValueError("two integer wall fields required")
    fields = [boxes[:4], boxes[4:]]
    for x, y, r, b in fields:
        if not (0 <= x < r <= 1280 and 0 <= y < b <= 720 and
                10 <= b-y <= 100 and 8 <= r-x <= 150):
            raise ValueError("invalid wall field")
    if boxes[2] > boxes[4]:
        raise ValueError("overlapping or reversed fields")
    return fields


def moving(image, previous):
    """Compact moving yellow candidates, plus a coarse court activity measurement."""
    import cv2
    if previous is None:
        return [], 0
    delta = cv2.absdiff(image, previous)
    change = cv2.inRange(cv2.cvtColor(delta, cv2.COLOR_BGR2GRAY), 20, 255)
    motion = cv2.countNonZero(change[82:310, 60:580])
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_and(change, cv2.inRange(hsv, (17, 119, 90), (42, 255, 255)))
    mask[300:] = 0
    mask[285:, :260] = 0
    candidates = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if not (3 <= max(w, h) <= 29 and min(w, h) >= 2 and max(w, h) < min(w, h)*4):
            continue
        area = cv2.contourArea(c)
        if area < 4:
            continue
        quality = min(1., area/18)*min(1., 2*area/(w*h))
        candidates.append([x+w/2, y+h/2, round(quality, 3)])
    return sorted(candidates, key=lambda a: -a[2])[:10], motion


def extract(video, lo, hi, boxes):
    import cv2
    import numpy as np
    fields = regions(boxes)
    scale = 2 if fields else 1
    height, width = 360*scale, 640*scale
    command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-ss", str(lo),
               "-t", str(hi-lo), "-i", str(video), "-an", "-filter_threads", "1",
               "-vf", f"fps={RATE},scale={width}:{height}", "-pix_fmt", "bgr24",
               "-f", "rawvideo", "-"]
    rows, previous = [], None
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        while raw := process.stdout.read(height*width*3):
            frame = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA) if fields else frame
            balls, motion = moving(small, previous)
            previous = small
            # Keep only whiteness of the two small fields, never faces or full frames.
            wall = [frame[y:b, x:r].min(axis=2).tobytes().hex() for x, y, r, b in fields]
            rows.append(dict(t=round(lo+(len(rows)+.5)/RATE, 5), balls=balls,
                             motion=motion, wall=wall))
        if process.wait():
            raise ValueError("cannot decode court video")
    if abs(len(rows)-(hi-lo)*RATE) > 2:
        raise ValueError("incomplete court observations")
    return rows


def observe(video, lock, lo, hi, boxes, folder, only=False):
    regions(boxes)
    if not (number(lo) and number(hi) and 0 <= lo < hi and hi-lo <= 120):
        raise ValueError("invalid court interval")
    token = signature([digest(Path(__file__)), lock, lo, hi, boxes])
    path = folder/f"court-{token}.json"
    if path.is_symlink():
        raise ValueError("unexpected court cache link")
    if not path.exists():
        if only:
            raise ValueError("missing court observations")
        rows = extract(video, lo, hi, boxes)
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        save_once(path, encode(dict(rows=rows, lock=signature([token, rows]))))
    packet = read(path)
    if signature([token, packet["rows"]]) != packet["lock"]:
        raise ValueError("changed court observations")
    return packet["rows"]
