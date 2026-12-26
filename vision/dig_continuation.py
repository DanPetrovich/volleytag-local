"""Additional visual evidence only. Keep the primary analysis and grades immutable."""

from math import hypot

from block_sweep import at
from dig_elevation import raised
from dig_flight import locate
from first_receiver import arm_distance
from receiver_actor import follow
from swing_chain import actor, linked, turns
from team_sequence import bends


def enriched(samples, motion):
    """Use colour to bridge a short gap near detections, never to seed a remote hit."""
    for i, ((t, balls), extra) in enumerate(zip(samples, motion, strict=True)):
        row = list(balls)
        for x, y, q, d in extra:
            if q < .24 or d > 39 or any(hypot(a-x, b-y) < max(d, k) for a, b, _, k in row):
                continue
            if any(.45*d < k < 2.1*d and hypot(x-a, y-b) < max(d, k)*min(6., 3.2*abs(j-i))
                   for j in range(max(0, i-3), min(len(samples), i+4))
                   for a, b, _, k in samples[j][1]):
                row.append([x, y, .6*q, d])
        yield t, row


def paths(samples, first):
    """Start at a supplied turn, even if the ball itself was hidden at impact."""
    hits = turns(samples)
    for p in bends(samples, first["time_s"]):
        if p["time_s"]-first["time_s"] < .4:
            continue
        one = linked(samples, first, p)
        if not one:
            continue
        for q in hits:
            if q["time_s"]-p["time_s"] < .36 or q["change"] < .73:
                continue
            two = linked(samples, p, q)
            if two:
                yield dict(second=p, third=q, flights=[one, two])


def partial(poses, point, side, net, role):
    """Allow one weaker landmark, never without a same-side body and arm."""
    x, y, t = point["x"], point["y"], point["time_s"]
    choices = []
    for i, frame in enumerate(poses):
        if abs(frame["t"]-t) > .125:
            continue
        for j, person in enumerate(frame["people"]):
            a, b, c, d = person["box"]
            h = d-b
            gap = arm_distance(person, x, y)
            if h < 60 or abs((a+c)/2-x) > .60*h or gap > .42:
                continue
            track = follow(poses, i, j)
            if len(track) < 5:
                continue
            depth = max(z-at(net, (u+v)/2) for k, l in track.items()
                        for u, _, v, z in [poses[k]["people"][l]["box"]])
            if (depth if side == "near" else -depth) < .05*h:
                continue
            # A small distant player needs a close wrist on consecutive observations.
            near = sum(abs(poses[k]["t"]-t) < .13 and
                       arm_distance(poses[k]["people"][l], x, y) < .20 for k, l in track.items())
            if gap < .16 and near >= 2:
                reason = "repeated_arm"
            elif role != "receiver" and h >= 90 and b-.36*h <= y <= b+.17*h:
                if gap > .32 and (role != "finisher" or abs((a+c)/2-x) > .38*h):
                    continue
                reason = "overhead"
            else:
                continue
            choices.append(dict(time_s=frame["t"], gap=round(gap, 3), depth=round(depth, 1),
                                side=side, box=person["box"], reason=reason))
    return min(choices, key=lambda a: a["gap"], default=None)


def body(frames, poses, point, side, net, role):
    wide = [f for f in frames if abs(f["t"]-point["time_s"]) <= .46]
    for view, rows in (("crop", poses), ("court", wide)):
        strong = actor(rows, point, side, net)
        if strong:
            return dict(strong, view=view, weak=False)
    other = "near" if side == "far" else "far"
    if actor(poses, point, other, net) or actor(wide, point, other, net):
        return None
    weak = partial(poses, point, side, net, role)
    return dict(weak, view="crop", weak=True) if weak else None


def recover(frames, motion, stamp, side, net, detail, primary):
    """Return only additions to the primary path. Never promote a turn to a grade."""
    if side not in ("near", "far"):
        raise ValueError("specify team side")
    result = dict(status="prior", point=None, sequence=None, opponent=None)
    if primary["sequence"]:
        return result
    samples = [(f["t"], f["balls"]) for f in frames]
    first = primary["first"]
    poses = None
    if not first:
        first, status = locate(samples, motion, stamp)
        result.update(status=status, point=first)
        if status == "possible_floor":
            poses = detail(first)
            arm = raised(poses, first, side, net)
            if not arm:
                return result
            result.update(status="elevated", arm=arm)
        elif status != "flight":
            return result
    merged = list(enriched(samples, motion))
    options = primary["possible_sequences"]
    source = "detector"
    if not primary["first"]:
        options = list(paths(samples, first))
    if not options:
        options = list(paths(merged, first))
        source = "colour"
    if not options and primary["first"]:
        return result
    receiver = body(frames, poses if poses is not None else detail(first), first, side, net, "receiver")
    result["receiver"] = receiver
    if not receiver:
        return result
    if not primary["first"] and not receiver["weak"]:
        other = "near" if side == "far" else "far"
        swings = []
        for hit in turns(samples):
            if (first["time_s"]-hit["time_s"] < .24 or hit["vy"] <= -.65
                    or hit["change"] < 1.05 or hypot(hit["vx"], hit["vy"]) < .85):
                continue
            fit = linked(samples, hit, first) or linked(merged, hit, first)
            if fit:
                hitter = actor(detail(hit), hit, other, net, True)
                if hitter:
                    swings.append(dict(hit=hit, fit=fit, hitter=hitter))
        if len(swings) == 1:
            result["opponent"] = swings[0]
    accepted = []
    for path in options:
        p, q = path["second"], path["third"]
        setter = body(frames, detail(p), p, side, net, "passer")
        if not setter or receiver["weak"] and setter["weak"]:
            continue
        finisher = body(frames, detail(q), q, side, net, "finisher")
        if finisher and sum(r["weak"] for r in (receiver, setter, finisher)) <= 1:
            accepted.append(dict(path, source=source, passer=setter, finisher=finisher))
    result["alternatives"] = len(accepted)
    if len(accepted) == 1:
        result["sequence"] = accepted[0]
    return result
