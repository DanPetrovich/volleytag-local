"""Check overhead contacts in crowds using shoulder motion and simultaneous jersey sightings."""

import math

from first_receiver import arm_distance, tracked_box, turns
from receiver_actor import follow
from receiver_gap import distance, height


def midpoint(a, b):
    return ((a[0]+b[0])*.5, (a[1]+b[1])*.5)


def shoulder(person):
    left, right = person["joints"][:2]
    if min(left[2], right[2]) >= .4 and height(person["box"]) >= 30:
        return midpoint(left, right)
    return None


def platform(person):
    centre = shoulder(person)
    a, b = person["joints"][4:6]
    h = height(person["box"])
    if (centre and min(a[2], b[2]) >= .4 and max(a[1], b[1]) < centre[1]-.035*h
            and math.dist(a[:2], b[:2]) <= .36*h):
        return centre, midpoint(a, b), h
    return None


def overhead(poses, t, x, y):
    """Match hands above the shoulders with upward motion through the bend."""
    points = []
    for i, f in enumerate(poses):
        if abs(f["t"]-t) > .18:
            continue
        for j, p in enumerate(f["people"]):
            pose = platform(p)
            if pose:
                centre, wrists, h = pose
                points.append((i, j, centre, wrists, h))
    for i, j, centre, wrists, h in points:
        dt = abs(poses[i]["t"]-t)
        error = math.dist(wrists, (x, y))/h
        if dt > .085 or error > .16:
            continue
        for k, _, neck, hands, size in points:
            span = poses[k]["t"]-poses[i]["t"]
            if not .02 <= abs(span) <= .16 or not .55 <= size/h < 1.8:
                continue
            if (math.dist(centre, neck) <= (.10+abs(span))*h
                    and (wrists[1]-hands[1])/span > .32*h
                    and math.dist(hands, (x, y)) < .29*size):
                yield error+.4*dt, i, j
                break


def resolve(samples, poses, readings, track, offset, hit, prior):
    if prior["receiver"] != "unknown" or not poses:
        return prior
    box = tracked_box(track, offset, hit["time_s"])
    if not box or height(box) < 28:
        return prior
    candidates = []
    for t, x, y in turns(samples, hit, height(box)):
        if candidates and t > candidates[0][0]+.10:
            break
        for cost, i, j in overhead(poses, t, x, y):
            candidates.append((t, cost, i, j, x, y))
    if not candidates:
        return prior
    t, _, i, j, x, y = min(candidates, key=lambda a: a[1])
    actor = poses[i]["people"][j]
    centre = shoulder(actor)
    scale = height(actor["box"])
    for _, _, k, q, _, _ in candidates:
        if math.dist(centre, shoulder(poses[k]["people"][q])) > .25*scale:
            return prior

    # Check that a distinct number 51 is present simultaneously. Shortened
    # bodies at the net can switch foot positions, so also compare shoulders.
    matches = []
    motion = follow(poses, i, j)
    for k, f in enumerate(poses):
        dt = abs(f["t"]-t)
        if dt > .36:
            continue
        ref = tracked_box(track, offset, f["t"])
        for q, p in enumerate(f["people"]):
            neck = shoulder(p)
            score = readings[k][q]
            if dt <= .11 and ref and distance(p["box"], ref) < .27 and arm_distance(p, x, y) <= .19:
                return prior
            if not score or score[1] < .95:
                continue
            if motion.get(k) == q:
                return prior
            if not neck:
                continue
            separation = math.dist(centre, neck)/scale
            if separation < .26+.6*dt or (dt <= .14 and arm_distance(p, x, y) <= .22):
                return prior
            if k in motion and ref and distance(p["box"], ref) <= .38 and separation > .42:
                matches.append((k, q))
    for k, q in matches:
        path = follow(poses, k, q)
        stamps = [poses[a]["t"] for a, b in matches if path.get(a) == b]
        if len(stamps) >= 3 and stamps[-1]-stamps[0] >= .075 and min(abs(s-t) for s in stamps) <= .2:
            return dict(receiver="other", reserve=True, reason="overhead_other", time_s=round(t, 6),
                        box=actor["box"], sightings=[stamps[0], stamps[-1]], previous=prior["reason"])
    return prior
