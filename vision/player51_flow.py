"""Check short player 51 detours against the source video, preserving the input proposals."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import player51_number as jersey
import player51_shoe_net as shoe
from evaluate_player51_trajectory import read_box
from player51_shoes import motion_state
from player51_trajectory import distance, state


def windows(times, path, starts):
    """Suggest one or two outliers between close observations in the same segment."""
    if len(times) != len(path) or any(t < 0 or not math.isfinite(t) for t in times):
        raise ValueError("invalid timeline")
    points = [state(c, 0.) if c else None for c in path]
    for i in range(len(path)-2):
        for j in (i+2, i+3):
            if j >= len(path) or not all(points[i:j+1]):
                continue
            if any(k in starts or not .08 <= times[k]-times[k-1] <= .31 for k in range(i+1, j+1)):
                continue
            a, b = points[i], points[j]
            if distance(a, b) > .40 or max(a.height, b.height) > 1.6*min(a.height, b.height):
                continue
            for k in range(i+1, j):
                w = (times[k]-times[i])/(times[j]-times[i])
                line = [(1-w)*x+w*y for x, y in zip(path[i]["box"], path[j]["box"])]
                if distance(state({"box": line}, 0.), points[k]) <= .40:
                    break
            else:
                yield i, j


def project(images, origin, anchor, targets):
    """Track torso features from one endpoint, dropping failed or inconsistent tracks."""
    import cv2
    import numpy as np

    x, y, u, v = anchor["box"]
    ox, oy = origin
    mask = np.zeros_like(images[0])
    dx, dy = u-x, v-y
    mask[round(y+.10*dy-oy):round(y+.72*dy-oy),
         round(x+.12*dx-ox):round(u-.12*dx-ox)] = 255
    pts = cv2.goodFeaturesToTrack(images[0], 64, .01, 3, mask=mask)
    if pts is None:
        return {}
    minimum = max(4, math.ceil(len(pts)*.2))
    seeds = pts.copy()
    result = {}
    for step in range(1, max(targets)+1):
        previous, current = images[step-1:step+1]
        new, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, pts, None, maxLevel=2)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(current, previous, new, None, maxLevel=2)
        keep = (ok & valid).astype(bool) & (np.linalg.norm(back-pts, axis=2) <= 1.5)
        seeds, pts = seeds[keep[:, 0]], new[keep[:, 0]]
        if len(pts) < minimum:
            return {}
        if step in targets:
            shifts = (pts-seeds)[:, 0]
            median = np.median(shifts, axis=0)
            support = np.linalg.norm(shifts-median, axis=1) <= max(3., dy*.10)
            if support.sum() < max(minimum, len(pts)/2):
                return {}
            tx, ty = map(float, np.median(shifts[support], axis=0))
            result[step] = {"box": [x+tx, y+ty, u+tx, v+ty]}
    return result


def estimate(images, origin, offsets, path):
    """Require independent tracks from both endpoints for every proposed position."""
    last = offsets[-1]
    forward = project(images, origin, path[0], offsets[1:-1])
    backward = project(images[::-1], origin, path[-1], [last-s for s in offsets[1:-1]])
    result = []
    for step, original in zip(offsets[1:-1], path[1:-1], strict=True):
        a, b = forward.get(step), backward.get(last-step)
        if not a or not b or distance(state(a, 0.), state(b, 0.)) > .28:
            return None
        box = {"box": [(x+y)/2 for x, y in zip(a["box"], b["box"])]}
        if distance(state(box, 0.), state(original, 0.)) < .30:
            return None
        result.append(box)
    return result


def load_models(shoes, number):
    return shoe.load_model(shoes), jersey.load_model(number)


def locate(frames, path, offsets, models):
    """Require local visual confirmation at every step when point tracks diverge."""
    import numpy as np

    h, w = frames[0].shape[:2]
    result = []
    for frame, step, old in zip(frames[1:-1], offsets[1:-1], path[1:-1], strict=True):
        t = step/offsets[-1]
        x, y, u, v = [(1-t)*a+t*b for a, b in zip(path[0]["box"], path[-1]["box"])]
        options = []
        for i in range(-2, 3):
            for j in range(-2, 3):
                dx, dy = i*.09*(v-y), j*.09*(v-y)
                if 0 <= x+dx < u+dx <= w and 0 <= y+dy < v+dy <= h:
                    options.append([x+dx, y+dy, u+dx, v+dy])
        shoes = shoe.predict(models[0], [shoe.patch(frame, b) for b in options])
        numbers = jersey.predict(models[1], [jersey.patch(frame, b) for b in options])
        strong = [b for b, foot, number in zip(options, shoes, numbers, strict=True)
                  if max(foot, number[1]) >= .9 and max(number[2:]) < .5]
        if len(strong) < 3:
            return None
        box = {"box": np.median(strong, axis=0).tolist()}
        if distance(state(box, 0.), state(old, 0.)) < .30:
            return None
        result.append(box)
    return result


def identity(frames, path, proposal, models, local):
    """Vote at distinct times. Never count shoes and jersey twice on one frame."""
    candidates = [path[0], *proposal, path[-1], *path[1:-1]]
    pairs = list(zip(frames + frames[1:-1], candidates, strict=True))
    shoes = shoe.predict(models[0], [shoe.patch(f, c["box"]) for f, c in pairs])
    numbers = jersey.predict(models[1], [jersey.patch(f, c["box"]) for f, c in pairs])
    support = [foot >= .35 or num[1] >= .95 for foot, num in zip(shoes, numbers, strict=True)]
    count = len(path)
    if any(n[2] >= .90 for n in numbers[:count]):
        return False
    if local and not all(support[:count]):
        return False
    if any(foot >= .70 for foot in shoes[count:]):
        return False
    if any(n[1] >= .95 for n in numbers[count:]):
        return min(shoes[:count]) >= .90 and max(shoes[count:]) < .10
    return sum(support[:count]) >= 2


def check_window(cap, fps, times, path, models):
    import cv2

    indices = [round(t*fps) for t in times]
    offsets = [i-indices[0] for i in indices]
    if len(set(offsets)) != len(indices):
        raise ValueError("video frame rate too low for these samples")
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, indices[0]) or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != indices[0]:
        raise ValueError("cannot seek to window")
    a, b = path[0]["box"], path[-1]["box"]
    pad = round(max(a[3]-a[1], b[3]-b[1])*.6)
    x, y = [max(0, int(min(a[k], b[k]))-pad) for k in (0, 1)]
    u, v = [math.ceil(max(a[k], b[k]))+pad for k in (2, 3)]
    frames, images = [], []
    for index in range(offsets[-1]+1):
        ok, frame = cap.read()
        if not ok:
            raise ValueError("cannot decode window")
        h, w = frame.shape[:2]
        if index in offsets:
            box = path[len(frames)]["box"]
            if box[0] < 0 or box[1] < 0 or box[2] > w or box[3] > h:
                raise ValueError("box outside source video")
            frames.append(frame)
        images.append(cv2.cvtColor(frame[y:v, x:u], cv2.COLOR_BGR2GRAY))
    proposal = estimate(images, (x, y), offsets, path)
    local = proposal is None
    if local and any(motion_state(times, path, i) == "jump" for i in range(1, len(path))):
        proposal = locate(frames, path, offsets, models)
    if not proposal:
        return "uncertain_motion", None
    for c in proposal:
        left, top, right, bottom = c["box"]
        if not (0 <= left < right <= w and 0 <= top < bottom <= h):
            return "outside", None
    if not identity(frames, path, proposal, models, local):
        return "uncertain_identity", None
    return ("localized" if local else "estimated"), proposal


def repair(video, times, path, starts, models):
    import cv2

    result, status = list(path), ["untouched"]*len(path)
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 1 <= fps <= 120:
            raise ValueError("expected video with valid frame rate")
        last_end = -1
        for i, j in windows(times, path, starts):
            if i < last_end:
                continue
            reason, proposal = check_window(cap, fps, times[i:j+1], path[i:j+1], models)
            status[i+1:j] = [reason]*(j-i-1)
            if proposal:
                result[i+1:j] = proposal
                last_end = j
    finally:
        cap.release()
    return result, status


COORDS = ("x1", "y1", "x2", "y2")
EXTRA = ["flow_status", "flow_motion", *("flow_"+name for name in COORDS)]


def annotate(video, source, output, models):
    if output.exists():
        raise FileExistsError(output)
    with source.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = reader.fieldnames or []
    required = ["time_s", "trajectory_motion", *("trajectory_"+name for name in COORDS)]
    if not rows or not set(required).issubset(fields) or set(EXTRA).intersection(fields):
        raise ValueError("expected an unmodified --trajectory CSV")
    if len(set(fields)) != len(fields) or any(None in r or None in r.values() for r in rows):
        raise ValueError("malformed CSV")
    times = [float(row["time_s"]) for row in rows]
    if any(t >= u for t, u in zip(times, times[1:])):
        raise ValueError("expected increasing times")
    path = [read_box(row, "trajectory_") for row in rows]
    starts = {i for i, row in enumerate(rows) if row["trajectory_motion"] == "start"}
    result, status = repair(video, times, path, starts, models)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields+EXTRA)
        for i, row in enumerate(rows):
            motion = "start" if i in starts else motion_state(times, result, i)
            box = result[i]["box"] if result[i] else [""]*4
            writer.writerow([*row.values(), status[i], motion, *box])
    return Counter(status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("csv", type=Path, help="trajectory from this same video")
    parser.add_argument("--shoe-model", type=Path, required=True)
    parser.add_argument("--number-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = load_models(args.shoe_model, args.number_model)
    print(dict(annotate(args.video, args.csv, args.output, models)))


if __name__ == "__main__":
    main()
