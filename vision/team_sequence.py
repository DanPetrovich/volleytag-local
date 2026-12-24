"""Recognize two consecutive team contacts in a wide view of the serve."""

import math

from block_sweep import at, flight
from first_receiver import arm_distance, tracked_box
from receiver_gap import compatible, distance, height
from serve_reception import bridges


def bends(samples, start):
    """Descend into the arms, then leave upwards. Merge estimates of one contact."""
    points = [[t, [[x, y, q] for x, y, q, d in balls if 5 <= d <= 52]]
              for t, balls in samples]
    proposals = []
    for i, (t, balls) in enumerate(samples):
        if t < start+.10:
            continue
        for x, y, q, diameter in balls:
            if not 5 <= diameter <= 52:
                continue
            size = max(9., min(diameter, 28.))
            a, _, dy = flight(points, i, -1, x, y, size)
            if a < .7 or dy < .22*size:
                continue
            b, _, vy = flight(points, i, 1, x, y, size)
            if min(a, b) >= .9 and a+b >= 2.5 and vy < -.22*size and dy-vy > .9*size:
                proposals.append((a+b+q, t, x, y, size))
            for stamp, u, v, conf, error, left, right, turn in bridges(points, i, x, y, size):
                if turn > .9 and error < .60:
                    proposals.append((left+right+max(q, conf)-error, stamp, u, v, size))
    contacts = []
    for score, t, x, y, size in sorted(proposals, reverse=True):
        if any(abs(t-c["time_s"]) < .13 and math.dist((x, y), (c["x"], c["y"])) < 3*size
               for c in contacts):
            continue
        contacts.append(dict(time_s=round(t, 6), x=round(x, 2), y=round(y, 2), size=round(size, 2)))
    return sorted(contacts, key=lambda x: x["time_s"])


def arc(samples, first, second):
    """Fit a projected parabola and demand observations along the whole flight.

    The depth ratio changes both horizontal speed and apparent curvature.
    Test candidate heights against the positions on both halves of the flight.
    """
    t0, t1 = first["time_s"], second["time_s"]
    span = t1-t0
    if not .34 <= span <= 2.2:
        return None
    data = [(t, (t-t0)/span, balls) for t, balls in samples if t0+.02 < t < t1-.02]
    if len(data) < 6:
        return None
    size = (first["size"]+second["size"])/2
    best, quality = None, None
    tol = max(12., 1.35*size)
    for ratio in (.50, .72, 1., 1.4, 2.):
        observations, estimates = [], []
        for t, f, balls in data:
            u = f*ratio/(1-f+ratio*f)
            x = first["x"]*(1-u)+second["x"]*u
            y = first["y"]*(1-u)+second["y"]*u
            curve = 4*f*(1-f)/(1-f+ratio*f)
            nearby = [(a, b, q) for a, b, q, d in balls if abs(a-x) < tol and 5 <= d <= 52]
            if .08 < f < .92:
                estimates.extend((y-b)/curve for _, b, _ in nearby)
            observations.append((t, x, y, curve, nearby))
        if len(estimates) < 3:
            continue
        # A high pass may leave the top of the picture. Require matching
        # observed flights on both sides, including the exit and re-entry.
        for rise in sorted(set(round(v) for v in estimates)):
            if not 1.15*size < rise < 240*span**2:
                continue
            seen, outside = [], []
            error = 0.
            for t, x, y, curve, nearby in observations:
                pred = y-curve*rise
                residual = min((math.hypot(a-x, b-pred) for a, b, _ in nearby), default=math.inf)
                if residual < tol:
                    seen.append(t)
                    error += residual
                elif pred < 0:
                    outside.append(t)
            if len(seen) < max(6, .68*(len(data)-len(outside))):
                continue
            if seen[2] >= t0+.5*span or seen[-3] <= t0+.5*span:
                continue
            if outside and not (seen[2] < outside[0] and seen[-3] > outside[-1]):
                continue
            if len(outside) > len(seen):
                # When most of the arc is above the image, require a longer
                # visible segment on each side and bound the extrapolation in seconds.
                if (outside[-1]-outside[0] > 1.12 or len(seen) < 12
                        or seen[5] >= outside[0] or seen[-6] <= outside[-1]):
                    continue
            times = [t0]+sorted(seen+outside)+[t1]
            if max(b-a for a, b in zip(times, times[1:])) > .20:
                continue
            if not best or (len(seen), -error) > quality:
                quality = (len(seen), -error)
                best = dict(frames=len(seen), total=len(data), outside=len(outside), rise=rise, depth=ratio)
    return best


def pairs(samples, start, hit):
    def near(point):
        return (abs(point["time_s"]-hit["time_s"]) <= .24
                and math.hypot(point["x"]-hit["x"], point["y"]-hit["y"]) <= 4*point["size"])

    contacts = bends(samples, start)
    for j, later in enumerate(contacts):
        for early in contacts[:j]:
            if not (near(later) or near(early)):
                continue
            support = arc(samples, early, later)
            if support:
                yield early, later, support, near(early)


def arms(poses, contact, side, net):
    """Require the same body at the ball on two frames on the receiving side."""
    t, x, y = contact["time_s"], contact["x"], contact["y"]
    nearby, matches = [], []
    for frame in poses:
        stamp = frame["t"]
        if abs(stamp-t) > .12:
            continue
        for person in frame["people"]:
            box = person["box"]
            h = height(box)
            if h < 30:
                continue
            depth = (box[3]-at(net, (box[0]+box[2])/2))/h
            if (depth if side == "near" else -depth) < -.12:
                continue
            cost = arm_distance(person, x, y)+.3*abs(stamp-t)
            if cost > .245:
                continue
            for when, other, previous in nearby:
                if (.02 <= stamp-when <= .12 and compatible(other, box, stamp-when)
                        and min(cost, previous) <= .20):
                    matches.append((cost+previous, box if cost < previous else other))
            nearby.append((stamp, box, cost))
    return min(matches)[1] if matches else None


def separated(track, offset, first, passer):
    """A later set must never hide an earlier possible reception by the target."""
    t = first["time_s"]
    touch = tracked_box(track, offset, t)
    if touch is None or height(touch) < 28:
        return False
    support = [s for s in track["samples"] if s["box"] and s.get("supported")
               and abs(s["t"]+offset-t) <= .34 and s.get("status") != "review_57"]
    if len(support) < 2:
        return False
    for box in [touch]+[tracked_box(track, offset, s["t"]+offset) for s in support]:
        if (not box or height(box) < 28 or not .42 <= height(passer)/height(box) <= 2.2
                or distance(box, passer) < .63):
            return False
        dx = first["x"]-(box[0]+box[2])/2
        dy = first["y"]-(box[1]+.3*height(box))
        if math.hypot(dx, dy) < .83*height(box):
            return False
    return True


def analyze(samples, row, hit, poses, track, offset, side, net, adjacent_poses):
    """Return evidence independently of old actions and receiver decisions."""
    options = list(pairs(samples, row["start"], hit))
    if not options:
        return dict(reason="no_link")
    if len(options) != 1:
        return dict(reason="ambiguous_link")
    first, second, path, is_first = options[0]
    result = dict(first=first, second=second, flight=path)
    if second["time_s"] > row["end"]:
        return dict(result, reason="uncertain_flight")
    later = arms(adjacent_poses(second) if is_first else poses, second, side, net)
    if not later:
        return dict(result, reason="uncertain_second")
    passer = arms(poses if is_first else adjacent_poses(first), first, side, net)
    if not passer or distance(passer, later) < .35:
        return dict(result, reason="uncertain_first")
    result.update(passer=passer, next_player=later)
    if is_first:
        return dict(result, reason="first_of_pair")
    if not separated(track, offset, first, passer):
        return dict(result, reason="possible_target_first")
    return dict(result, reason="second_touch")


def route(prior, sequence):
    if prior["receiver"] != "unknown" or sequence["reason"] != "second_touch":
        return prior
    first = sequence["first"]
    return dict(receiver="other", reserve=True, reason="earlier_team_pass",
                time_s=first["time_s"], box=sequence["passer"], previous=prior["reason"])
