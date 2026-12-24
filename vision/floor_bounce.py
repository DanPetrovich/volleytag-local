"""Conservative floor rebound evidence. Never infer a miss from an absent wrist."""

import math

from block_sweep import at
from first_receiver import arm_distance
from team_sequence import bends


def leg(samples, point, direction, shift=0.):
    """Fit a short segment through impact in ball diameters per 40 milliseconds."""
    data, slopes = [], []
    for stamp, balls in samples:
        dt = (stamp-point["time_s"])*25-shift
        if not .45 <= direction*dt <= 5.2:
            continue
        coords = [((a-point["x"])/point["size"], (b-point["y"])/point["size"])
                  for a, b, _, size in balls if .35 <= size/point["size"] <= 2.5]
        if coords:
            data.append((dt, coords))
            slopes.extend((x/dt, y/dt) for x, y in coords if y < -.25 and math.hypot(x, y) <= 3*abs(dt))
    best = None
    for vx, vy in slopes:
        residuals = [(abs(dt), min(math.hypot(x-vx*dt, y-vy*dt) for x, y in coords))
                     for dt, coords in data]
        aligned = [(age, err) for age, err in residuals if err <= .55]
        if len(aligned) < 3 or min(a for a, _ in aligned) > 2.1 or max(a for a, _ in aligned) < 2.7:
            continue
        quality = (len(aligned), -sum(err**2 for _, err in aligned))
        if not best or quality > best[0]:
            best = quality, vx, vy
    return best


def rebound(samples, point):
    # A turn can be between frames. Use one shared time for both fits,
    # selected by support and residuals before testing the velocities.
    fits = []
    for shift in (0., -.4, .4):
        incoming = leg(samples, point, -1, shift)
        outgoing = leg(samples, point, 1, shift)
        if incoming and outgoing:
            rank = tuple(a+b for a, b in zip(incoming[0], outgoing[0]))
            fits.append((rank, incoming[1:], outgoing[1:]))
    if not fits:
        return None
    _, (ix, iy), (ox, oy) = max(fits, key=lambda fit: fit[0])
    # A passive rebound usually preserves the direction along the floor.
    # This is an image-space guard, not a physical restitution measurement.
    if iy < .32 or oy > -.17 or not .18 <= -oy/iy <= 1.35:
        return None
    if abs(ix-ox) > .42+.12*abs(ix) or ix*ox < -.07:
        return None
    return [round(v, 3) for v in (ix, iy, ox, oy)]


def player_near(poses, point):
    """Protect low digs, feet, and contacts between two observations."""
    t, x, y = point["time_s"], point["x"], point["y"]
    before = after = False
    for frame in poses:
        dt = frame["t"]-t
        if abs(dt) > .13:
            continue
        for person in frame["people"]:
            a, b, c, d = person["box"]
            if d-b < 28:
                continue
            before |= dt < 0
            after |= dt > 0
            if arm_distance(person, x, y) <= .22:
                return True
            if abs(dt) <= .085 and math.hypot(max(a-x, 0, x-c), max(b-y, 0, y-d)) < .75*point["size"]:
                return True
    return not (before and after)


def earlier_contact(samples, poses, t):
    """A deflection into the floor can still be a reception."""
    near = []
    for stamp, balls in samples:
        if not .09 < t-stamp <= .44:
            continue
        if any(arm_distance(person, x, y) <= .15
               for frame in poses if abs(stamp-frame["t"]) <= .025
               for person in frame["people"] for x, y, _ in balls):
            if any(.02 <= stamp-prev <= .10 for prev in near):
                return True
            near.append(stamp)
    return False


def depth(point, net):
    """Signed image distance below the floor line under the net, in ball diameters."""
    return (point["y"]-at(net, point["x"]))/point["size"]


def analyze(observation, poses, wide, samples, row, hit, side, net, server=None):
    points = [p for p in observation["candidates"]
              if math.hypot(hit["x"]-p["x"], hit["y"]-p["y"]) <= 2.5*p["size"]]
    if len(points) != 1:
        return dict(reason="uncertain_path")
    point = points[0]
    t = point["time_s"]
    evidence = dict(impact=point)
    position = depth(point, net)
    if (position if side == "near" else -position) < -1.5:
        return dict(evidence, reason="wrong_side")
    if player_near(poses, point):
        return dict(evidence, reason="possible_contact")
    if point["changed"] is None or point["changed"] > .10:
        return dict(evidence, reason="obstructed")
    if point.get("source") == "crop":
        local = [[stamp, [[x, y, q, point["size"]] for x, y, q in balls]] for stamp, balls in samples]
        velocity = rebound(local, point)
    else:
        velocity = rebound(observation["samples"], point) or rebound(wide, point)
    if not velocity:
        return dict(evidence, reason="uncertain_rebound")
    evidence["velocity"] = velocity
    if earlier_contact(samples, poses, t):
        return dict(evidence, reason="earlier_contact")
    previous = [p for p in bends(wide, row["start"]) if p["time_s"] < t-.15]
    if previous:
        # A near-side serve is not a possible first pass by a far-side player.
        # This is asymmetric: a high near-side ball can project above the
        # floor line, so the reverse case remains ambiguous.
        if not (server == "opponent" and side == "far" and len(previous) == 1
                and depth(previous[0], net) > 1.5 and position < -1.5):
            return dict(evidence, reason="earlier_turn")
        evidence["opponent_turn"] = previous[0]
    return dict(evidence, reason="floor_rebound")


def route(prior, sequence, floor):
    """The reserve affects new replays only. Never demote an existing reception."""
    if (prior["receiver"] != "unknown" or sequence["reason"] != "no_link"
            or floor["reason"] != "floor_rebound"):
        return prior
    return dict(receiver="away", reserve=True, reason="floor_rebound",
                time_s=floor["impact"]["time_s"], previous=prior["reason"])
