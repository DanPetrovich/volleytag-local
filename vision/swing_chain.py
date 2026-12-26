"""Link impacts on a continuous court clock. Never infer a swing from a jump alone."""

import math

from block_sweep import at, flight
from first_receiver import arm_distance
from receiver_actor import follow
from team_sequence import arc, bends


def turns(samples):
    """Also find hits that drive the ball down, including a short occlusion of the hand."""
    points = [(t, [b[:3] for b in balls]) for t, balls in samples]
    proposals = []
    for i, (t, balls) in enumerate(samples):
        for x, y, q, d in balls:
            size = max(10., min(d, 30.))
            a, ax, ay = flight(points, i, -1, x, y, size)
            if a < 1.15 or ay < .21*size:
                continue
            for gap in range(min(6, len(points)-i)):
                for u, v, conf in points[i+gap][1] if gap else [(x, y, q)]:
                    b, bx, by = flight(points, i+gap, 1, u, v, size)
                    if b < 1.05 or a+b < 3.35:
                        continue
                    dx, dy = ax-bx, ay-by
                    change = math.hypot(dx, dy)/size
                    if change < .55 or math.hypot(bx, by) < .26*size:
                        continue
                    # Intersection in space and time, in units of one frame.
                    rx, ry = u-gap*bx-x, v-gap*by-y
                    dt = (dx*rx+dy*ry)/(dx*dx+dy*dy)
                    error = math.hypot(rx-dx*dt, ry-dy*dt)/size
                    if gap and (not .1 <= dt <= gap-.1 or error > .65):
                        continue
                    stamp = t+(points[i+gap][0]-t)*dt/max(gap, 1)
                    score = a+b+min(conf, q)-error-.17*gap+min(2, change)*.55
                    proposals.append(dict(time_s=round(stamp, 5), x=round(x+ax*dt, 2),
                                          y=round(y+ay*dt, 2), size=size, support=round(score, 2),
                                          vx=round(bx/size, 3), vy=round(by/size, 3),
                                          change=round(change, 3)))
    contacts = []
    for p in sorted(proposals, key=lambda p: -p["support"]):
        if not any(abs(p["time_s"]-c["time_s"]) < .18 and
                   math.hypot(p["x"]-c["x"], p["y"]-c["y"]) < 5*p["size"] for c in contacts):
            contacts.append(p)
    return sorted(contacts, key=lambda p: p["time_s"])


def linked(samples, a, b):
    """Direct drive or high set. The ordinary pass fit requires appreciable curvature."""
    fit = arc(samples, a, b)
    if fit:
        return fit
    span = b["time_s"]-a["time_s"]
    if not .25 <= span <= 2.3:
        return None
    data = [((t-a["time_s"])/span, balls) for t, balls in samples
            if a["time_s"]+.02 < t < b["time_s"]-.02]
    size = (a["size"]+b["size"])/2
    best = None
    for depth in (.46, .62, .82, 1., 1.24, 1.6, 2., 2.5):
        flight_path = []
        for f, balls in data:
            u = f*depth/(1-f+depth*f)
            x = a["x"]*(1-u)+b["x"]*u
            y = a["y"]*(1-u)+b["y"]*u
            flight_path.append((f, y, 4*f*(1-f)/(1-f+depth*f),
                                [v for u, v, _, _ in balls if abs(u-x) < 1.55*size]))
        for g in (50, 70, 90, 110, 135, 165, 195):
            rise = g*span**2
            seen, outside, missing = [], [], 0
            for f, y, curve, nearby in flight_path:
                pred = y-curve*rise
                if any(abs(v-pred) < 1.5*size for v in nearby):
                    seen.append(f)
                elif pred < 0:
                    outside.append(f)
                else:
                    missing += 1
            if (len(seen) < 5 or seen[1] >= .45 or seen[-2] <= .55 or missing > .48*len(seen)
                    or outside and (len(seen) < 8 or seen[2] >= min(outside)
                                    or seen[-3] <= max(outside) or len(outside) > 31)):
                continue
            fs = [0]+sorted(seen+outside)+[1]
            if any((v-u)*span > .215 for u, v in zip(fs, fs[1:])):
                continue
            if not best or len(seen) > best["frames"]:
                best = dict(frames=len(seen), total=len(data), outside=len(outside),
                            rise=round(rise, 2), depth=depth)
    return best

def routes(frames, stamp):
    """Shortlist by trajectory only. Retain the anchor even when both branches fail."""
    samples = [(f["t"], f["balls"]) for f in frames]
    hits = turns(samples)
    passes = bends(samples, stamp-2.26)
    anchors = [p for p in passes if abs(p["time_s"]-stamp) <= .23]
    result = dict(first=None, incoming=[], continuations=[])
    if len(anchors) != 1:
        return result
    first = result["first"] = anchors[0]
    for hit in hits:
        if (hit["time_s"] < first["time_s"]-.24 and hit["vy"] > -.65
                and hit["change"] >= .85 and math.hypot(hit["vx"], hit["vy"]) > .75):
            fit = linked(samples, hit, first)
            if fit:
                result["incoming"].append(dict(hit=hit, fit=fit))
    for p in passes:
        if p["time_s"]-first["time_s"] < .4:
            continue
        one = linked(samples, first, p)
        if not one:
            continue
        for hit in hits:
            if hit["time_s"]-p["time_s"] < .36 or hit["change"] < .73:
                continue
            two = linked(samples, p, hit)
            if two:
                result["continuations"].append(dict(second=p, third=hit, flights=[one, two]))
    return result

def motion(track, h):
    """Measure the raised wrist and its follow-through relative to the moving shoulder."""
    best = None
    for arm in (0, 1):
        observations = []
        for dt, person in track:
            js = person["joints"]
            shoulder, wrist = js[arm], js[4+arm]
            if min(shoulder[2], wrist[2]) < .27:
                continue
            observations.append((dt, (wrist[0]-shoulder[0])/h, (shoulder[1]-wrist[1])/h))
        for t, x, up in observations:
            if not -.27 <= t <= .015 or up < .09:
                continue
            for after, u, v in observations:
                if not (.045 <= after <= .24 and .075 <= after-t <= .34):
                    continue
                moved = math.hypot(u-x, up-v)
                if moved < .19 or up-v < .1:
                    continue
                score = (moved+up, t, after, up, moved)
                best = max(best, score) if best else score
    if best:
        _, t, after, up, moved = best
        return dict(start=round(t, 3), finish=round(after, 3), lift=round(up, 3),
                    displacement=round(moved, 3))
    return None


def actor(poses, point, side, net, strike=False):
    """Check a short reciprocal body track, using feet before/after any jump."""
    t, x, y = point["time_s"], point["x"], point["y"]
    choices = []
    for i, frame in enumerate(poses):
        if abs(frame["t"]-t) > .105:
            continue
        for j, person in enumerate(frame["people"]):
            a, b, c, d = person["box"]
            h = d-b
            gap = arm_distance(person, x, y)
            if (h < 78 or gap > (.31 if strike else .26) or abs((a+c)/2-x) > .63*h
                    or strike and (y > b+.19*h or point["change"] < 1.05
                                   or math.hypot(point["vx"], point["vy"]) < .85)):
                continue
            track = [(poses[k]["t"]-t, poses[k]["people"][l])
                     for k, l in sorted(follow(poses, i, j).items())]
            if len(track) < 5:
                continue
            depth = max(y2-at(net, (x1+x2)/2) for _, p in track for x1, _, x2, y2 in [p["box"]])
            if (depth if side == "near" else -depth) < .035*h:
                continue
            swing = motion(track, h) if strike else None
            if strike and not swing:
                continue
            choices.append((gap+abs(frame["t"]-t)*.4, dict(side=side, box=person["box"],
                            time_s=frame["t"], gap=round(gap, 3), depth=round(depth, 1), swing=swing)))
    return min(choices, key=lambda x: x[0])[1] if choices else None


def analyze(frames, stamp, side, net, detail):
    if side not in ("near", "far"):
        raise ValueError("specify team side")
    other = "near" if side == "far" else "far"
    paths = routes(frames, stamp)
    first = paths["first"]
    out = dict(first=first, opponent=None, sequence=None,
               possible_swings=paths["incoming"], possible_sequences=paths["continuations"])
    if not first or not (paths["incoming"] or paths["continuations"]):
        return out
    receiver = actor(detail(first), first, side, net)
    if not receiver:
        return out
    hits, chains = [], []
    for path in paths["incoming"]:
        contact = path["hit"]
        hitter = actor(detail(contact), contact, other, net, True)
        if hitter:
            hits.append(dict(path, hitter=hitter, receiver=receiver))
    for path in paths["continuations"]:
        p, q = path["second"], path["third"]
        setter = actor(detail(p), p, side, net)
        if not setter:
            continue
        poses = detail(q)
        third = actor(poses, q, side, net)
        if third:
            attack = actor(poses, q, side, net, True)
            chains.append(dict(path, receiver=receiver, passer=setter, finisher=third, attack=attack))
    if len(hits) == 1:
        out["opponent"] = hits[0]
    if len(chains) == 1:
        out["sequence"] = chains[0]
    return out


def suggestion(item, observed):
    """Shadow proposal. Keep every unknown and never invent a free ball from a missing swing."""
    action, result = item["action"], item["result"]
    if not item["uncertain"] and not item["pending"]:
        if observed["opponent"] and action == "freeball":
            action, result = "defense", None
        chain = observed["sequence"]
        if chain and chain["attack"] and action == "defense" and result in (None, "in_play"):
            result = "positive"
    return dict(action=action, result=result)
