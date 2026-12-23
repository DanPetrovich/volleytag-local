"""Propose a replay of a possible first pass. Never replace or grade an action."""

import math

from block_sweep import flight

# Normalize outputs for the same trajectory thresholds at either end of the court.
WIDTH, HEIGHT = 1280, 720


def load_ball_model(weights):
    import os
    import torch
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO
    torch.set_num_threads(3)
    return YOLO(str(weights))


def observe(capture, fps, offset, row, track, model):
    """Scan independent of any proposed contact time. Centre each crop on a nearby track sample."""
    import cv2
    step = max(1, round(fps/25))
    first = max(0, math.floor((row["start"]-offset-.10)*fps))
    end = min(row["start"]+2.55, row["end"]+.32)
    last = min(int(capture.get(7))-1, math.ceil((end-offset)*fps))
    if first >= last or not capture.set(1, first) or abs(capture.get(1)-first) > .5:
        raise ValueError("unseekable serve")
    samples, crops, positions = [], [], []
    w, h = track["width"], track["height"]
    if (capture.get(3), capture.get(4)) != (w, h):
        raise ValueError("unexpected tracker dimensions")
    valid = [s for s in track["samples"] if s["box"]]
    for i in range(first, last+1):
        if not capture.grab():
            raise ValueError("incomplete serve")
        if (i-first) % step:
            continue
        samples.append([round(offset+i/fps, 6), []])
        near = min(valid, key=lambda s: abs(s["t"]-i/fps), default=None)
        if not near or abs(near["t"]-i/fps) > .65:
            continue
        ok, image = capture.retrieve()
        if not ok:
            raise ValueError("failed to decode serve")
        x1, y1, x2, y2 = near["box"]
        side = min(h, w, max(round(w*.24), round((y2-y1)*3.8)))
        left = max(0, min(w-side, round((x1+x2-side)/2)))
        top = max(0, min(h-side, round(y1+.15*(y2-y1)-side/2)))
        crops.append(cv2.resize(image[top:top+side,left:left+side], (512,512)))
        positions.append((len(samples)-1, left, top, side/512))
    for j in range(0,len(crops),10):
        batch = crops[j:j+10]
        preds = model.predict(batch, device="cpu", imgsz=512, batch=len(batch),
                              conf=.045, verbose=False, classes=[0])
        for (k, left, top, scale), pred in zip(positions[j:j+10], preds, strict=True):
            for (x,y,_,_), q in zip(pred.boxes.xywh.tolist(), pred.boxes.conf.tolist(), strict=True):
                samples[k][1].append([round((x*scale+left)*WIDTH/w, 2),
                                      round((y*scale+top)*HEIGHT/h, 2), round(q, 4)])
    return samples


def serving_team(previous, row):
    """The winner serves next. A cut, score gap or set change leaves it unknown."""
    if not previous or previous["set"] != row["set"] or previous["after"] != row["before"]:
        return None
    diff = tuple(a-b for a, b in zip(previous["after"], previous["before"], strict=True))
    return {(1, 0): "own", (0, 1): "opponent"}.get(diff)


def proximity(track, offset, t, x, y):
    """Soft support for a ball at playable height, including an outstretched arm."""
    best = None
    for s in track["samples"]:
        dt = abs(s["t"]+offset-t)
        box = s["box"]
        if not box or dt > .38:
            continue
        h = (box[3]-box[1])*HEIGHT/track["height"]
        if h < 28:
            continue
        dx = (x - (box[0]+box[2])*.5*WIDTH/track["width"])/h
        dy = (y - box[1]*HEIGHT/track["height"])/h
        if abs(dx) > .68 or not -.42 <= dy <= .86:
            continue
        cost = (dx/.35)**2 + (max(0., abs(dy-.21)-.21)/.25)**2 + (dt/.23)**2
        weight = math.exp(-.5*cost)*(1. if s["supported"] else .78)
        if best is None or weight > best[0]:
            best = weight, h
    return best


def bridges(samples, index, x, y, size):
    """Extrapolate across a few frames where the ball blends into the arms.

    Intersect the incoming and outgoing segments in time. Keep only changes
    with a small two-dimensional residual and measured motion on both sides.
    """
    a, ax, ay = flight(samples, index, -1, x, y, size)
    if a < .65 or ay < .18*size:
        return
    for gap in (2, 3, 4, 5):
        j = index+gap
        if j >= len(samples):
            break
        for u, v, q in samples[j][1]:
            b, bx, by = flight(samples, j, 1, u, v, size)
            fast = ay > size and by < -size
            if b < 1.1 or by > -.20*size or a+b < (2.6 if fast else 3.2):
                continue
            if a < 1.1 and not fast:
                continue
            dx, dy = ax-bx, ay-by
            rx, ry = u-gap*bx-x, v-gap*by-y
            dt = (dx*rx + dy*ry)/(dx*dx + dy*dy)
            if not .25 <= dt <= gap-.25:
                continue
            error = math.hypot(rx-dx*dt, ry-dy*dt)/size
            if error > .85:
                continue
            t = samples[index][0]+(samples[j][0]-samples[index][0])*dt/gap
            yield t, x+ax*dt, y+ay*dt, q, error, a, b, math.hypot(dx, dy)/size


def candidates(samples, track, offset, row):
    """Rank possible contacts by inbound flight, change of direction and player proximity."""
    peaks = []
    for i, (t, balls) in enumerate(samples):
        age = t-row["start"]
        if not .30 <= age <= 2.25 or t > row["end"]:
            continue
        for x, y, q in balls:
            player = proximity(track, offset, t, x, y)
            if not player:
                continue
            weight, h = player
            size = max(8., .12*h)
            for when, u, v, conf, error, a, b, turn in bridges(samples, i, x, y, size):
                position = proximity(track, offset, when, u, v)
                if not position or when > min(row["end"], row["start"]+2.25):
                    continue
                score = (position[0]*min(1., (a+b)/4)*(.6+.4*max(q, conf))*
                         math.exp(-error**2-.5*((when-row["start"]-1.10)/.68)**2))
                peaks.append(dict(time_s=round(when, 6), x=round(u, 2), y=round(v, 2),
                                  score=round(score, 4), bend=round(turn, 3), bridged=True,
                                  proximity=round(position[0], 3), inbound=round(a, 3), outbound=round(b, 3)))
            a, ax, ay = flight(samples, i, -1, x, y, size)
            b, bx, by = flight(samples, i, 1, x, y, size)
            if a < 1.15 or a+b < 2.1 or ay < -.15*size:
                continue
            bend = math.hypot(ax-bx, ay-by)/size if b >= .9 else 0.
            fit = min(1., (a+b)/5)*(.55+.45*q)
            time_weight = math.exp(-.5*((age-1.10)/.68)**2)
            score = weight*fit*time_weight*(.4+min(1., bend))
            peaks.append(dict(time_s=t, x=x, y=y, score=round(score, 4),
                              bend=round(bend, 3), proximity=round(weight, 3),
                              inbound=round(a, 3), outbound=round(b, 3)))
    return sorted(peaks, key=lambda hit: -hit["score"])


def propose(samples, track, offset, row, server):
    if server == "own":
        return None
    peaks = candidates(samples, track, offset, row)
    if not peaks or peaks[0]["score"] < .32:
        return None
    return dict(peaks[0], rally=row["id"], review_only=True, action="reception", result=None)
