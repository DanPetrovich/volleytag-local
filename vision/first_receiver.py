"""Attribute a candidate first pass to the tracked player, a neighbour, or neither.

All coordinates here use the ball detector's 1280 by 720 plane. No journal,
reader votes or subsequent actions are inputs to this decision.
"""

import math
from statistics import median

from block_sweep import flight
from contact_evidence import association
from serve_reception import HEIGHT, WIDTH, bridges


def tracked_box(track, offset, t):
    """Match the video timestamp to the player track, without extrapolating across a long loss."""
    valid = [(s["t"]+offset, s["box"]) for s in track["samples"]
             if s["box"] and abs(s["t"]+offset-t) <= .34]
    if not valid:
        return None
    left = max((x for x in valid if x[0] <= t), default=None)
    right = min((x for x in valid if x[0] >= t), default=None)
    stamp, box = min(valid, key=lambda x: abs(x[0]-t))
    if left and right and 0 < right[0]-left[0] <= .36:
        alpha = (t-left[0])/(right[0]-left[0])
        box = [a*(1-alpha)+b*alpha for a, b in zip(left[1], right[1], strict=True)]
    elif abs(stamp-t) > .17:
        return None
    return [v*scale for v, scale in zip(box, [WIDTH/track["width"], HEIGHT/track["height"]]*2, strict=True)]


def arm_distance(person, x, y):
    """Distance to an extended palm or forearm. Below-shoulder contacts count too."""
    height = person["box"][3]-person["box"][1]
    if height < 28:
        return math.inf
    distances = []
    joints = person["joints"]
    for elbow, wrist in zip(joints[2:4], joints[4:6]):
        u, v, q = wrist
        if q < .32:
            continue
        dx, dy = u-elbow[0], v-elbow[1]
        along = ((x-u)*dx+(y-v)*dy)/max(1., dx*dx+dy*dy)
        a = min(.4, max(-.85, along)) if elbow[2] >= .30 else 0.
        distance = math.hypot(x-u-a*dx, y-v-a*dy)/height
        distances.append(distance+.07*(1-q))
    return min(distances, default=math.inf)


def evidence(poses, track, offset, t, x, y):
    """Measure target support and repeated evidence for a distinct pair of arms."""
    own, rivals, clear, resting = [], [], [], []
    for frame in poses:
        dt = frame["t"]-t
        if abs(dt) > .165:
            continue
        box = tracked_box(track, offset, frame["t"])
        if box is None or not frame["people"]:
            continue
        people = sorted(frame["people"], key=lambda p: association(box, p))
        target = people[0]
        if association(box, target) > .32:
            continue
        h = target["box"][3]-target["box"][1]
        if h < 28 or box[3] <= box[1] or not .55 <= h/(box[3]-box[1]) <= 1.65:
            continue
        dist = arm_distance(target, x, y)
        if abs(dt) <= .11:
            own.append(dist+.42*abs(dt))
            for person in people[1:]:
                if association(box, person) < .35:
                    continue
                gap = arm_distance(person, x, y)
                if gap < .17:
                    rivals.append((gap+.42*abs(dt), frame["t"], person))
        joints = target["joints"]
        if min(j[2] for j in joints[4:]) >= .45:
            clear.append((dt, dist))
            # Body-relative positions distinguish a waiting player from a moving
            # platform even when a ball passes directly in front of one wrist.
            if min(j[2] for j in joints[:2]) >= .45:
                depth = min((w[1]-s[1])/h for w, s in zip(joints[4:], joints[:2]))
                spread = math.dist(joints[4][:2], joints[5][:2])/h
                resting.append((depth, spread))
    # A single bad frame or a changing neighbour is not a second witness.
    other, rect = math.inf, None
    for gap, stamp, person in rivals:
        for second, when, neighbour in rivals:
            if (.02 <= when-stamp <= .10 and association(person["box"], neighbour) <= .29
                    and max(gap, second) < other):
                other, rect = max(gap, second), person["box"]
    # Require usable wrists on both sides before interpreting negative evidence.
    visible = (sum(-.165 <= dt <= -.015 for dt, _ in clear) >= 2 and
               sum(.015 <= dt <= .165 for dt, _ in clear) >= 2)
    idle = (visible and len(resting) >= 5 and min(d for d, _ in resting) > .14
            and min(s for _, s in resting) > .16 and median(s for _, s in resting) > .23
            and max(d for d, _ in resting)-min(d for d, _ in resting) < .13)
    return dict(own=min(own, default=math.inf), other=other, box=rect,
                frames=len(own), visible=visible, clear=clear, idle=idle)


def turns(samples, hit, height):
    """Find nearby deflections, including a contact masked by another player."""
    t0, x0, y0 = hit["time_s"], hit["x"], hit["y"]
    size = max(8., .12*height)
    points = []
    for i, (t, balls) in enumerate(samples):
        if abs(t-t0) > .38:
            continue
        for x, y, q in balls:
            if math.hypot(x-x0, y-y0) > 1.7*height:
                continue
            a, ax, ay = flight(samples, i, -1, x, y, size)
            b, bx, by = flight(samples, i, 1, x, y, size)
            if (min(a, b) >= 1.2 and ay > .18*size and by < -.18*size and
                    math.hypot(ax-bx, ay-by) >= .9*size):
                points.append((t, x, y))
            for when, u, v, _, error, _, _, turn in bridges(samples, i, x, y, size):
                if turn >= .9 and error <= .5 and abs(when-t0) <= .32:
                    points.append((when, u, v))
    # A distant turn must be connected by observations between it and the
    # original marker. An isolated ball elsewhere cannot identify a receiver.
    for when, u, v in sorted(points):
        if math.hypot(u-x0, v-y0) > 1.9*height:
            continue
        if abs(when-t0) > .13:
            # Two observations bunched near the later turn cannot bridge the gap.
            halves = set()
            for t, balls in samples:
                fraction = (t-t0)/(when-t0)
                if not .1 < fraction < .9:
                    continue
                px, py = x0+fraction*(u-x0), y0+fraction*(v-y0)
                if any(math.hypot(x-px, y-py) < .24*height for x, y, _ in balls):
                    halves.add(fraction >= .5)
            if len(halves) != 2:
                continue
        yield when, u, v


def attribute(samples, poses, track, offset, hit):
    """Only strong contrary evidence can route a new replay to the separate reserve."""
    t, x, y = hit["time_s"], hit["x"], hit["y"]
    box = tracked_box(track, offset, t)
    if box is None or box[3]-box[1] < 28:
        return dict(receiver="unknown", reserve=False, reason="track_gap")
    h = box[3]-box[1]
    current = evidence(poses, track, offset, t, x, y)
    if current["frames"] < 3:
        return dict(receiver="unknown", reserve=False, reason="pose_gap")
    contacts = []
    for when, u, v in turns(samples, hit, h):
        data = evidence(poses, track, offset, when, u, v)
        if data["frames"] >= 3:
            contacts.append((when, data))
    # A later set by the target cannot erase evidence for a different first receiver.
    own = min([current["own"]]+[d["own"] for when, d in contacts if abs(when-t) <= .14])
    first_own = min((when for when, d in contacts if d["own"] <= .19), default=math.inf)
    for when, data in contacts:
        if when >= first_own-.10:
            break
        if (data["other"] <= .17 and .235 < data["own"] < math.inf and
                (when < t-.14 or own > .205 or current["idle"])):
            return dict(receiver="other", reserve=True, reason="other_arms",
                        time_s=round(when, 6), box=data["box"])
    if current["idle"] and own > .105:
        return dict(receiver="away", reserve=True, reason="resting_arms")
    if own <= .19 and abs(first_own-t) <= .14:
        return dict(receiver="target", reserve=False, reason="target_arms")
    if current["visible"]:
        clear = [distance for _, distance in current["clear"]]
        far = min(clear) > .245 and median(clear) > .32
        if far and own > .245:
            return dict(receiver="away", reserve=True, reason="arms_away")
    return dict(receiver="unknown", reserve=False, reason="ambiguous")
