"""Additional, video-only search for possible blocks in a fixed rally timeline."""

from __future__ import annotations

import math


def at(line, x):
    x1, y1, x2, y2 = line
    return y1 + (y2-y1)*(x-x1)/(x2-x1)


def region(geometry):
    """Tape and floor coordinates are measured on a 640 by 360 reference frame."""
    tape, floor = geometry["tape"], geometry["net"]
    for line in (tape, floor):
        x1, y1, x2, y2 = line
        if not (0 <= x1 < x2 <= 640 and 0 <= y1 <= 360 and 0 <= y2 <= 360):
            raise ValueError("invalid court geometry")
    a, b = max(0, tape[0]-24), min(640, tape[2]+24)
    heights = [at(floor, x)-at(tape, x) for x in (a, b)]
    if not all(30 <= h <= 180 for h in heights):
        raise ValueError("expected floor below net tape")
    top = min(at(tape, x)-.74*h for x,h in zip((a,b), heights))
    bottom = max(at(tape, x)+.48*h for x,h in zip((a,b), heights))
    return math.floor(a), max(0, math.floor(top)), math.ceil(b), min(360, math.ceil(bottom))


def observe(capture, fps, offset, geometry, row):
    """Scan all play near the net, before looking at player position or any prior read."""
    import cv2
    a, b, c, d = region(geometry)
    width, height = capture.get(3), capture.get(4)
    left, right = round(width*a/640), round(width*c/640)
    top, bottom = round(height*b/360), round(height*d/360)
    stride = max(1, round(fps/25))
    first = max(0, math.floor((row["start"]-offset-.2)*fps))
    last = min(int(capture.get(7))-1, math.ceil((row["end"]-offset+.2)*fps))
    if first >= last or not capture.set(1, first) or abs(capture.get(1)-first) > .5:
        raise ValueError("unseekable rally")
    previous, out = None, []
    for i in range(first, last+1):
        if not capture.grab():
            raise ValueError("incomplete rally")
        if (i-first) % stride:
            continue
        ok, frame = capture.retrieve()
        if not ok:
            raise ValueError("frame decode failed")
        cut = cv2.resize(frame[top:bottom,left:right], ((c-a)*2,(d-b)*2))
        hsv = cv2.cvtColor(cut, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, (18, 123, 80), (42, 255, 255))
        balls = []
        if previous is not None:
            moving = cv2.absdiff(previous, cut)
            delta = cv2.cvtColor(moving, cv2.COLOR_BGR2GRAY)
            mask = cv2.bitwise_and(yellow, cv2.inRange(delta, 14, 255))
            for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                u, v, w, h = cv2.boundingRect(contour)
                if w*h < 14:
                    continue
                x, y = a+(u+w/2)/2, b+(v+h/2)/2
                edge = at(geometry["tape"], x)
                scale = at(geometry["net"], x)-edge
                diameter = .087*scale*2
                if not (-.68*scale <= y-edge <= .42*scale and .23*diameter <= max(w,h) <= 2.2*diameter):
                    continue
                size = cv2.contourArea(contour)/diameter**2
                if size < .022:
                    continue
                # Favour a full, moving yellow patch but retain partial views at a hand.
                quality = min(1., size/.21)*min(1., 2.5*min(w,h)/max(w,h))
                balls.append([x, y, round(quality, 4)])
        previous = cut
        out.append([round(offset+i/fps, 6), sorted(balls, key=lambda ball: -ball[2])[:10]])
    return out


def flight(samples, index, step, x, y, diameter):
    """Best straight segment on one side of a possible impact, tolerating gaps."""
    candidates = []
    for gap in (1, 2, 3, 4):
        j = index + gap*step
        if not 0 <= j < len(samples):
            break
        candidates.extend((gap, (px-x)/gap, (py-y)/gap, q) for px,py,q in samples[j][1]
                          if math.hypot(px-x, py-y) < 4*diameter*gap)
    best = None
    for gap, vx, vy, q in candidates:
        speed = math.hypot(vx, vy)/diameter
        if speed < .16:
            continue
        hits = {}
        for dt, dx, dy, quality in candidates:
            error = math.hypot(vx-dx, vy-dy)*dt/diameter
            if error < .63:
                hits[dt] = max(hits.get(dt, 0), (.35+.65*quality)*math.exp(-2*error**2))
        strength = sum(hits.values())
        if best is None or strength > best[0]:
            best = (strength, vx*step, vy*step)
    return best or (0., 0., 0.)


def nearby(track, offset, t, x, edge, scale):
    """Use neighbouring player positions, even if the central sample is missing."""
    best = 0.
    for sample in track["samples"]:
        dt = abs(sample["t"]+offset-t)
        box = sample["box"]
        if not box or dt > .4:
            continue
        dx = abs((box[0]+box[2])*320/track["width"]-x)/scale
        head = (box[1]*360/track["height"]-edge)/scale
        foot = (box[3]*360/track["height"]-edge)/scale
        if dx > .52 or not .42 < foot < 1.36 or head > .45:
            continue
        cost = (dx/.33)**2 + (dt/.31)**2 + (max(0., head-.05)/.25)**2 + ((foot-.87)/.39)**2
        support = 1. if sample["supported"] else .8
        best = max(best, support*math.exp(-.5*cost))
    return best


def find_passes(samples, geometry, track, offset, row):
    """Propose review windows, not touches. A deflection helps but is not required."""
    events = []
    for i, (t, balls) in enumerate(samples):
        if not row["start"] <= t <= row["end"]:
            continue
        for x, y, q in balls:
            edge = at(geometry["tape"], x)
            scale = at(geometry["net"], x)-edge
            altitude = (edge-y)/scale
            if not -.13 <= altitude <= .38 or q < .22:
                continue
            player = nearby(track, offset, t, x, edge, scale)
            if player < .14:
                continue
            diameter = scale*.087
            a, ax, ay = flight(samples, i, -1, x, y, diameter)
            b, bx, by = flight(samples, i, 1, x, y, diameter)
            if max(a,b) < 1.55 or a+b < 2.45:
                continue
            speed = max(math.hypot(ax,ay), math.hypot(bx,by))/diameter
            if speed < .39:
                continue
            bend = math.hypot(ax-bx, ay-by)/diameter if min(a,b) >= .9 else 0.
            fit = min(1., (a+b)/5)*(.6+.4*q)
            score = player*fit*(1+min(1.5, bend))*math.exp(-8*(altitude-.12)**2)
            events.append(dict(t=t, x=x, y=y, score=round(score, 4), bend=round(bend, 3),
                               player=round(player, 3), fit=round(fit, 3)))
    kept = []
    for event in sorted(events, key=lambda e: -e["score"]):
        if event["score"] >= .50 and all(abs(old["t"]-event["t"]) > .8 for old in kept):
            kept.append(event)
    return sorted(kept, key=lambda e: e["t"])
