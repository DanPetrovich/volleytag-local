"""Offline player 51 re-identification after a sustained loss of visual evidence."""

import math
from contextlib import contextmanager
from functools import lru_cache

from player51_context import blocked, shift
from player51_trajectory import state
from route_player51_temporal import iou


def positive(c):
    return bool(c and max(c["number"][2:]) < .85 and
                (c["shoe"] >= .8 or c["number"][1] >= .95))


def rival(c):
    return bool(c and c["number"][2] >= .70 and c["shoe"] < .35)


def cost(a, b):
    """Match from the shoulders. Feet are often missing during a crossing."""
    left, right = state(a, 0.), state(b, 0.)
    h = max(left.height, right.height)
    return (math.hypot(left.x-right.x, a["box"][1]-b["box"][1])/h
            + .17*abs(math.log(left.height/right.height)))


def parts(times, cuts, rows):
    start = None
    for i, row in enumerate(rows):
        usable = row["reason"] not in ("exit", "review_exit", "edge_recovery") and (
            row["phase"] != "serve_setup")
        if start is not None and (not usable or i in cuts or times[i]-times[i-1] > .5):
            yield start, i
            start = None
        if start is None and usable:
            start = i
    if start is not None:
        yield start, len(times)


def conflicts(times, path, start, stop):
    """Ungrounded stretch or multiple readings of 57. Ignore a lone positive flicker."""
    reliable = [False]*(stop-start)
    for i in range(start+1, stop):
        if positive(path[i-1]) and positive(path[i]) and cost(path[i-1], path[i]) < .42:
            reliable[i-start-1] = reliable[i-start] = True
    left = start
    for right in range(start, stop+1):
        if right < stop and not reliable[right-start]:
            continue
        if right > left:
            rivals = [i for i in range(left, right) if rival(path[i])]
            if len(rivals) >= 2 or times[right-1]-times[left] >= 1.4-1e-6:
                yield left, right, rivals
        left = right+1


def confirmed(times, groups, i, start, stop):
    """Find an unambiguous chain with repeated personal evidence on distinct frames."""
    choices = []
    for c in groups[i]:
        if not positive(c):
            continue
        votes = [c]
        for direction in (-1, 1):
            last = c
            for j in range(i+direction, stop if direction > 0 else start-1, direction):
                if abs(times[j]-times[i]) > .8+1e-6:
                    break
                q = min((v for v in groups[j] if not blocked(v)), key=lambda v: cost(last, v),
                        default=None)
                if q is None or cost(last, q) > .35:
                    break
                if positive(q):
                    votes.append(q)
                last = q
        if len(votes) >= 3 and (sum(q["shoe"] >= .8 for q in votes) >= 2
                               or sum(q["number"][1] >= .95 for q in votes) >= 2):
            choices.append(c)
    if not choices or any(shift(c, choices[0]) > .35 for c in choices):
        return None
    return max(choices, key=lambda q: q["shoe"]+q["number"][1]+q["direct_confidence"])


def different(c, old):
    return not old or (iou(c["box"], old["box"]) < .30 and shift(c, old) > .35)


def follow(images, first, current, previous, seed):
    """Match the visible head and shoulders to the last and the original template."""
    import cv2

    x, y, u, v = previous["box"]
    height, width = images(current).shape
    h = v-y
    dx, dy = max(4, round(.15*h)), max(10, round(.42*h))
    pad = round(.19*h)
    cx, top = round((x+u)/2), round(y)
    if not (dx+pad <= cx <= width-dx-pad and pad <= top <= height-dy-pad):
        return None
    patch = images(current+1)[top:top+dy, cx-dx:cx+dx]
    if patch.std() < 12:
        return None
    search = images(current)[top-pad:top+dy+pad, cx-dx-pad:cx+dx+pad]

    # The white tape of the net can dominate ordinary template matching.
    # Remove the average brightness of each scanline before comparing.
    def texture(image):
        f = image.astype("float32")
        return f-f.mean(axis=1, keepdims=True)

    scores = cv2.matchTemplate(texture(search), texture(patch), cv2.TM_CCOEFF_NORMED)
    _, peak, _, (px, py) = cv2.minMaxLoc(scores)
    tx, ty = px-pad, py-pad
    if peak < .57 or math.hypot(tx, ty) > .20*h:
        return None
    a, b, r, _ = seed["box"]
    center = round((a+r)/2)
    if not (dx <= center <= width-dx and 0 <= b <= height-dy):
        return None
    original = images(first)[round(b):round(b)+dy, center-dx:center+dx]
    region = search[py:py+dy, px:px+2*dx]
    if min(texture(original).std(), texture(region).std()) < 8:
        return None
    if cv2.matchTemplate(texture(region), texture(original), cv2.TM_CCOEFF_NORMED)[0, 0] < .42:
        return None
    if not (0 <= x+tx < u+tx <= width and 0 <= y+ty < v+ty <= height):
        return None
    return {"box": [x+tx, y+ty, u+tx, v+ty]}


def recover(data, rows, frame=None):
    """Use only the original context to certify identity. Never remove an input box."""
    times, groups = data["times"], data["groups"]
    if (not len(rows) == len(times) == len(groups)
            or any(t < 0 or not math.isfinite(t) for t in times)
            or any(t >= u for t, u in zip(times, times[1:]))):
        raise ValueError("one context row per frame required")
    path = [r["person"] for r in rows]
    out = [dict(person=c, status="keep") for c in path]
    for start, stop in parts(times, set(data["cuts"]), rows):
        for left, right, rivals in conflicts(times, path, start, stop):
            for i in rivals:
                out[i]["status"] = "review_57"
            anchors = {}
            for i in range(left, right):
                q = confirmed(times, groups, i, start, stop)
                if q is None or (positive(path[i]) and different(q, path[i])):
                    continue
                anchors[i] = q
                if different(q, path[i]):
                    out[i] = dict(person=q, status="identity")
            if right < stop:
                witness = confirmed(times, groups, right, start, stop)
                if witness and not different(witness, path[right]):
                    anchors[right] = path[right]
            if len(rivals) < 2:
                continue
            for first, target in sorted(anchors.items()):
                if first <= left or first-1 in anchors:
                    continue
                seed = target
                for j in range(first-1, left-1, -1):
                    if (j in anchors or times[first]-times[j] > 1.8+1e-6 or
                            positive(path[j]) or not different(target, path[j])):
                        break
                    if not any(abs(times[r]-times[j]) <= .61 for r in rivals):
                        break
                    best = min((q for q in groups[j] if not blocked(q) and different(q, path[j])),
                               key=lambda q: cost(q, target), default=None)
                    if (best and cost(best, target) < .20 and max(best["number"][2:]) < .65
                            and .68 < state(best, 0.).height/state(seed, 0.).height < 1.4):
                        target = best
                        out[j] = dict(person=target, status="backward")
                    elif frame and (candidate := follow(frame, first, j, target, seed)):
                        if not different(candidate, path[j]):
                            break
                        target = candidate
                        out[j] = dict(person=target, status="template")
                    else:
                        break
    return out


@contextmanager
def video_frames(video, data):
    """Share a small cache of contested frames between offline passes."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 1 <= fps <= 120:
            raise ValueError("invalid video for re-identification")

        @lru_cache(maxsize=12)
        def frame(i):
            target = round(data["times"][i]*fps)
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, target) or round(cap.get(1)) != target:
                raise ValueError("cannot seek to return window")
            ok, image = cap.read()
            if not ok:
                raise ValueError("cannot decode return window")
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        yield frame
    finally:
        cap.release()


def recover_video(video, data, rows):
    with video_frames(video, data) as frame:
        return recover(data, rows, frame)
