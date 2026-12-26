"""Check a briefly obscured attacker between the approach and the landing."""

from statistics import median

from block_sweep import at
from contact_owner import gap, scale
from receiver_actor import follow
from route_player51_temporal import iou


def anchors(rows, frames, point, side, net):
    """Use one unambiguous detector box per frame, outside the hand contact."""
    result = []
    for frame, players in zip(frames, rows, strict=True):
        dt = frame["t"]-point["time_s"]
        if not (-.85 <= dt <= -.12 or .28 <= dt <= .86):
            continue
        choices = []
        for person in players:
            a, _, c, d = person["box"]
            x, size = (a+c)/2, scale(person)
            if (d-at(net, x))*(1 if side == "near" else -1) <= 0 or person["score"] < .55:
                continue
            if abs(x-point["x"]) > .98*size or not .72 < (d-point["y"])/size < 2:
                continue
            choices.append((dt, x, size, person))
        if len(choices) > 1:
            return []
        result.extend(choices)
    return result


def hand_at(frames, point, x, velocity, height):
    for i, frame in enumerate(frames):
        dt = frame["t"]-point["time_s"]
        if abs(dt) > .13:
            continue
        for j, person in enumerate(frame["people"]):
            a, top, c, _ = person["box"]
            size = scale(person)
            error = abs((a+c)/2-(x+dt*velocity))/height
            if not .65 < size/height < 1.68 or error > .23:
                continue
            distance = gap(person, point, "arm")
            if distance > .39 or point["y"] > top+.24*size:
                continue
            path = follow(frames, i, j)
            if any(score > .45 and iou(frames[k]["people"][l]["box"], box) > .45
                   for k, l in path.items() for box, score in frames[k]["direct"]):
                yield dict(time_s=frame["t"], box=person["box"], distance=round(distance, 4))


def approach(frames, extra, point, side, net, orange, readings):
    """Both ends must be seen. Projection alone cannot claim the touch."""
    rows = anchors(readings, frames, point, side, net)
    if not rows:
        return None
    before = [r for r in rows if r[0] < 0]
    after = [r for r in rows if r[0] > 0]
    if min(len(before), len(after)) < 2:
        return None
    for segment in (before, after):
        for (t, x, h, _), (u, y, w, _) in zip(segment, segment[1:]):
            if u-t > .34 or abs(x-y) > 1.65*(u-t)*max(h, w):
                return None
    numbers = sum(r[3]["number"][1] >= .90 for r in rows)
    shoes = sum(orange and r[3]["shoe"] >= .75 for r in rows)
    if (numbers < 2 and shoes < 3) or any(max(r[3]["number"][2:]) > .95 for r in rows):
        return None
    t, x, _, takeoff = before[-1]
    u, y, _, landing = after[0]
    h = median(r[2] for r in rows)
    velocity = (y-x)/(u-t)
    intercept = x-t*velocity
    if u-t > .96 or abs(velocity) > 1.35*h or abs(intercept-point["x"]) > .38*h:
        return None
    hands = [info for poses in (frames, extra) if poses
             for info in hand_at(poses, point, intercept, velocity, h)]
    if not hands:
        return None
    best = min(hands, key=lambda a: a["distance"])
    if any(other["distance"] <= best["distance"]+.07 and iou(other["box"], best["box"]) < .35
           for other in hands):
        return None
    return dict(best, player="51", reason="approach", number51=numbers, shoes=shoes,
                before=takeoff["box"], after=landing["box"], frames=len(rows))
