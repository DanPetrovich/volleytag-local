"""Local motion and background evidence around a suspected floor impact."""

import math

from serve_reception import HEIGHT, WIDTH, proximity
from team_sequence import bends


def motion(image, previous):
    """Small moving yellow regions. They must still pass trajectory and contact checks."""
    import cv2
    mask = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (13, 146, 97), (39, 255, 255))
    delta = cv2.cvtColor(cv2.absdiff(image, previous), cv2.COLOR_BGR2GRAY)
    mask = cv2.bitwise_and(mask, cv2.inRange(delta, 18, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    balls = []
    for outline in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(outline)
        area = cv2.contourArea(outline)
        if max(w, h) > 50 or min(w, h) < 3 or area < 6:
            continue
        quality = min(1., area/45)*min(1., 2*min(w, h)/max(w, h))
        balls.append([round((x+w/2)*4/3, 2), round((y+h/2)*4/3, 2),
                      round(quality, 4), max(10., max(w, h)*1.5)])
    return sorted(balls, key=lambda a: -a[2])[:8]


def background(frames, point):
    """Estimate background change before and after the ball clears the impact area."""
    import numpy as np
    radius = round(point["size"]*.75)
    x, y = round(point["x"]*.75), round(point["y"]*.75)
    patches = []
    for sign in (-1, 1):
        values = [image[y-radius:y+radius, x-radius:x+radius] for stamp, image in frames
                  if .13 <= sign*(stamp-point["time_s"]) <= .27]
        if len(values) < 3 or values[0].shape[:2] != (2*radius, 2*radius):
            return None
        patches.append(np.median(values, axis=0))
    return round(float((np.max(np.abs(patches[0]-patches[1]), axis=2) > 25).mean()), 4)


def observe(reader, hit, wide, track):
    """Use actual timestamps. Store only points and scalar evidence, never patches."""
    import cv2
    fps, cap, offset = reader.fps, reader.capture, reader.offset
    step = max(1, round(fps/25))
    centre = round((hit["time_s"]-offset)*fps)
    radius = round(.46*fps/step)*step
    first = max(0, centre-radius)
    last = min(int(cap.get(7))-1, centre+radius)
    if first >= last or not cap.set(1, first) or abs(cap.get(1)-first) > .5:
        raise ValueError("unseekable bounce window")
    frames, samples = [], []
    for i in range(first, last+1):
        if not cap.grab():
            raise ValueError("incomplete bounce window")
        if (i-centre) % step:
            continue
        ok, image = cap.retrieve()
        if not ok:
            raise ValueError("undecodable bounce frame")
        small = cv2.resize(image, (WIDTH*3//4, HEIGHT*3//4))
        stamp = round(i/fps+offset, 6)
        if frames:
            samples.append([stamp, motion(small, frames[-1][1])])
        frames.append((stamp, small))
    candidates = []
    for source in (samples, wide):
        for point in bends(source, hit["time_s"]-.26):
            if abs(point["time_s"]-hit["time_s"]) > .15:
                continue
            if any(abs(point["time_s"]-p["time_s"]) < .10 and
                   math.hypot(point["x"]-p["x"], point["y"]-p["y"]) <= max(p["size"], point["size"])
                   for p in candidates):
                continue
            candidates.append(dict(point, changed=background(frames, point)))
    if not candidates:
        # The crop detector saved centres, not boxes. Reuse its original
        # marker and scale. The two legs still need independent observations.
        player = proximity(track, offset, hit["time_s"], hit["x"], hit["y"])
        if player:
            point = {k: hit[k] for k in ("time_s", "x", "y")}
            point.update(size=max(8., .12*player[1]), source="crop")
            candidates.append(dict(point, changed=background(frames, point)))
    return dict(samples=samples, candidates=candidates)
