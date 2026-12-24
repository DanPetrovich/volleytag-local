"""Second look at unresolved first passes when the tracker or the pose briefly disappears."""

import math

from first_receiver import arm_distance, tracked_box, turns
from serve_reception import HEIGHT, WIDTH


def height(rect):
    return rect[3]-rect[1]


def distance(a, b):
    """Foot position is less sensitive than the torso to raised or extended arms."""
    size = max(1., (height(a)+height(b))*.5)
    return math.hypot((a[0]+a[2]-b[0]-b[2])*.5, a[3]-b[3])/size


def compatible(a, b, dt):
    return (.56 < height(a)/height(b) < 1.78 and
            distance(a, b) <= .15+1.35*dt)


def lerp(a, b, fraction):
    return [x+fraction*(y-x) for x, y in zip(a, b, strict=True)]


def outside_track(track, offset, t):
    """Find a pair of anchors independently of the possibly swapped box at impact."""
    scale = [WIDTH/track["width"], HEIGHT/track["height"]]*2
    sides = []
    for sign in (-1, 1):
        choices = []
        for s in track["samples"]:
            dt = sign*(s["t"]+offset-t)
            if not s["box"] or not .09 <= dt <= .68 or s.get("status") == "review_57":
                continue
            rect = [v*k for v, k in zip(s["box"], scale, strict=True)]
            if height(rect) >= 28:
                choices.append((dt, rect, s.get("supported", False)))
        if not choices:
            return None
        sides.append(min(choices, key=lambda x: x[0]+(.2 if not x[2] else 0)))
    (d1, a, ok1), (d2, b, ok2) = sides
    if d1+d2 > 1.05 or not compatible(a, b, d1+d2):
        return None
    return (t-d1, a), (t+d2, b), ok1 and ok2


def position(anchors, t):
    (ta, a), (tb, b), _ = anchors
    return lerp(a, b, max(0., min(1., (t-ta)/(tb-ta))))


def identify(poses, readings, track, offset, t):
    """Require a stable pose sequence on each side. The two sides can use different cues."""
    motion = outside_track(track, offset, t)
    sides = []
    for sign in (-1, 1):
        rows = []
        for frame, numbers in zip(poses, readings, strict=True):
            stamp = frame["t"]
            dt = (stamp-t)*sign
            if not .07 <= dt <= .47:
                continue
            box = tracked_box(track, offset, stamp)
            ref = position(motion, stamp) if motion else box
            if ref is None:
                continue
            for p, score in zip(frame["people"], numbers, strict=True):
                rect = p["box"]
                if height(rect) < 30 or not .55 <= height(rect)/max(1., height(ref)) <= 1.7:
                    continue
                gap = distance(rect, ref)
                number = score is not None and score[1] >= .95
                wrong = score is not None and max(score[2:]) >= .95
                if wrong or gap > 1.65 or (not number and gap > .30):
                    continue
                # Even a repeated misread on a bystander must not override a
                # continuous, independently supported track on both sides.
                if motion and motion[2] and gap > .36:
                    continue
                rows.append((stamp, rect, number, gap))
        votes = []
        for stamp, rect, number, gap in rows:
            nearby = [(s, r, n) for s, r, n, _ in rows if .02 <= abs(s-stamp) <= .17
                      and compatible(rect, r, abs(stamp-s))]
            if not nearby:
                continue
            numbered = number and any(n for _, _, n in nearby)
            if not numbered and (gap > .25 or not motion):
                continue
            cost = gap*.25+abs(stamp-t) - (1. if numbered else 0.)
            votes.append((cost, stamp, rect, numbered))
        if not votes:
            return None
        sides.append(min(votes, key=lambda x: x[0]))
    (_, ta, a, na), (_, tb, b, nb) = sides
    if not compatible(a, b, tb-ta):
        return None
    if na and nb and distance(a, b) > .20+.85*(tb-ta):
        return None
    if not (na and nb):
        if not motion or not (motion[2] or na or nb):
            return None
        if max(distance(rect, position(motion, stamp)) for stamp, rect in ((ta, a), (tb, b))) > .36:
            return None
    return (ta, a), (tb, b), na and nb


def witnesses(poses, readings, anchors, t, x, y):
    """Track candidate arms over the bend, requiring separation from the predicted target."""
    own, rivals = [], []
    for frame, numbers in zip(poses, readings, strict=True):
        stamp = frame["t"]
        if abs(stamp-t) > .105:
            continue
        target = position(anchors, stamp)
        for p, score in zip(frame["people"], numbers, strict=True):
            rect = p["box"]
            if height(rect) < 28 or not .48 <= height(rect)/height(target) <= 2.:
                continue
            gap = arm_distance(p, x, y)
            if gap > .19:
                continue
            separation = distance(rect, target)
            if separation < .26 or (score and score[1] >= .95):
                own.append((stamp, p, gap))
            elif separation > .32:
                rivals.append((stamp, p, gap))

    def pair(points):
        options = []
        for stamp, p, gap in points:
            for when, other, second in points:
                if not .02 <= when-stamp <= .105:
                    continue
                if not compatible(p["box"], other["box"], when-stamp):
                    continue
                cost = max(gap, second)+.32*max(abs(stamp-t), abs(when-t))
                if cost <= .19:
                    options.append((cost, p["box"] if abs(stamp-t) < abs(when-t) else other["box"]))
        return min(options, default=None)
    return bool(own), pair(own), pair(rivals)


def recover(samples, poses, readings, track, offset, hit, prior):
    """Resolve unknowns only. Do not use the absence of a hand as a rejection."""
    if prior["receiver"] != "unknown" or not poses:
        return prior
    t = hit["time_s"]
    anchors = identify(poses, readings, track, offset, t)
    if anchors is None:
        return prior
    box = position(anchors, t)
    own, other, possible = [], [], []
    for stamp, x, y in turns(samples, hit, height(box)):
        if not anchors[0][0] <= stamp <= anchors[1][0]:
            continue
        near, home, away = witnesses(poses, readings, anchors, stamp, x, y)
        if near:
            possible.append(stamp)
        if home:
            own.append((stamp, home))
        if away:
            other.append((stamp, away))
    if not (own or other):
        return prior
    first = min(when for when, _ in own+other)
    # Different estimates of one bend may be several frames apart.
    likely = [v for v in own if v[0] <= first+.10]
    rival = [v for v in other if v[0] <= first+.10]
    if rival and any(s <= first+.10 for s in possible):
        return prior
    winner = min(likely or rival, key=lambda v: v[1][0])
    return dict(receiver="target" if likely else "other", reserve=not likely,
                reason="gap_target" if likely else "gap_other", time_s=round(winner[0], 6),
                box=winner[1][1], anchors=[round(s, 6) for s, _ in anchors[:2]],
                numbered=anchors[2], previous=prior["reason"])
