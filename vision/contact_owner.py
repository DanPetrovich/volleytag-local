"""Visual attribution of a ball turn. No forecast votes, action grades or player labels."""

from math import hypot, inf
from statistics import median

from block_sweep import at
from first_receiver import arm_distance
from receiver_actor import follow
from route_player51_temporal import iou


def scale(person):
    a, b, c, d = person["box"]
    # A dive can turn a tall box into a wide one.
    return max(1., d-b, .78*(c-a))


def on_side(track, side, net):
    depths = []
    for _, person in track:
        a, b, c, d = person["box"]
        depths.append((d-at(net, (a+c)/2))/scale(person))
    # A jumping blocker must land on the same side.
    depth = sorted(depths)[int(.85*len(depths))]
    return depth > .04 if side == "near" else depth < -.04


def votes(poses, path, orange):
    """Count independent frames, never transfer numbers across a track break."""
    nums, peer, other, shoes, direct = 0, 0, 0, 0, 0
    for i, j in path.items():
        frame = poses[i]
        p = frame["people"][j]
        if p["clipped"]:
            continue
        _, own, rival, different = p["number"]
        nums += own >= .95
        peer += rival >= .95
        other += different >= .95
        if orange and p["shoe"] >= .75:
            shoes += 1
        direct += any(q >= .45 and iou(p["box"], box) >= .45 for box, q in frame["direct"])
    return dict(number51=nums, number57=peer, other=other, shoes=shoes, detector=direct)


def identity(counts):
    n, m, o = (counts[k] for k in ("number51", "number57", "other"))
    s, d = counts["shoes"], counts["detector"]
    own = n >= 3 or s >= 3 and (d >= 2 or n >= 1)
    if own and m+o < max(3, .5*n):
        return "51"
    if not own and n < 3 and s < 3 and d < 2:
        if m >= 3 and m > o:
            return "57"
        if o >= 4 and o > m:
            return "other"
    return "unknown"


def foot_gap(person, x, y, leg):
    """A shoe can extend past the ankle. Bound the extrapolation by shin length."""
    joints = person["joints"]
    kx, ky, q = joints[8+leg]
    ax, ay, r = joints[10+leg]
    if min(q, r) < .30:
        return inf
    u, v = ax-kx, ay-ky
    along = max(-.18, min(.48, ((x-ax)*u+(y-ay)*v)/max(1., u*u+v*v)))
    return hypot(x-ax-along*u, y-ay-along*v)/scale(person)


def swinging_foot(track, stamp, leg):
    """Exclude an immobile shoe, including a ball bouncing by a standing player."""
    close, earlier = [], []
    for t, person in track:
        a, b, q = person["joints"][10+leg]
        u, v, r = person["joints"][11-leg]
        if min(q, r) < .30:
            continue
        h = scale(person)
        if -.35 <= t-stamp <= -.12:
            earlier.append(((a-u)/h, (v-b)/h))
        if abs(t-stamp) <= .09 and v-b > .075*h:
            close.append(((a-u)/h, (v-b)/h))
    if len(earlier) < 2 or len(close) < 2:
        return False
    x0, y0 = (median(values) for values in zip(*earlier))
    return any(hypot(x-x0, y-y0) > .16 for x, y in close)


def gap(person, point, limb):
    x, y = point["x"], point["y"]
    if limb == "arm":
        return arm_distance(person, x, y)*(person["box"][3]-person["box"][1])/scale(person)
    return foot_gap(person, x, y, limb)


def drifting(track, point):
    """Veto an idle wrist in projection or a hand that only arrives later."""
    earlier, nearby, later = [], [], []
    for t, person in track:
        dt = t-point["time_s"]
        distance = gap(person, point, "arm")
        if abs(dt) <= .34 and distance < 1:
            bucket = earlier if dt < -.13 else later if dt > .13 else nearby
            bucket.append(distance)
    if not nearby or min(len(earlier), len(later)) < 2:
        return False
    before, during, after = map(median, (earlier, nearby, later))
    return after < min(nearby)-.06 or max(before, during, after)-min(before, during, after) < .035


def contacts(poses, point, side, net, orange):
    stamp = point["time_s"]
    for limb in ("arm", 0, 1):
        pool = []
        for i, frame in enumerate(poses):
            dt = abs(frame["t"]-stamp)
            if dt > .125:
                continue
            for j, person in enumerate(frame["people"]):
                distance = gap(person, point, limb)
                if distance <= (.23 if limb == "arm" else .15):
                    pool.append((distance+.4*dt, i, j))
        used = set()
        for cost, i, j in sorted(pool):
            if (i, j) in used:
                continue
            path = follow(poses, i, j)
            if len(path) < 5 or used.intersection(path.items()):
                continue
            track = [(poses[k]["t"], poses[k]["people"][l]) for k, l in sorted(path.items())]
            if not on_side(track, side, net):
                continue
            close = [value for value, k, l in pool if path.get(k) == l]
            if len(close) < 2 or cost > (.225 if limb == "arm" else .15):
                continue
            if limb == "arm" and drifting(track, point):
                continue
            if limb != "arm" and not swinging_foot(track, stamp, limb):
                continue
            used.update(path.items())
            counts = votes(poses, path, orange)
            yield dict(player=identity(counts), part="arm" if limb == "arm" else "foot",
                       distance=round(cost, 4), near_frames=len(close), frames=len(path),
                       time_s=poses[i]["t"], box=poses[i]["people"][j]["box"], votes=counts)


def attribute(poses, point, side, net, orange):
    if side not in ("near", "far") or type(orange) is not bool:
        raise ValueError("specify team side and shoe setting")
    options = sorted(contacts(poses, point, side, net, orange), key=lambda o: o["distance"])
    unknown = dict(player="unknown", part=None)
    if not options:
        return dict(unknown, reason="no_limb")
    best = options[0]
    if len(options) > 1 and options[1]["distance"] < best["distance"]+.07:
        return dict(unknown, reason="competing")
    if best["player"] == "unknown":
        return dict(best, reason="identity")
    return dict(best, reason="linked")

def extend(poses, path):
    """Reconnect a partial pose to a fuller box, stopping at a second plausible body."""
    path = dict(path)
    for step in (-1, 1):
        i = min(path) if step == -1 else max(path)
        while 0 <= i+step < len(poses):
            j = i+step
            if abs(poses[i]["t"]-poses[j]["t"]) > .055:
                break
            person = poses[i]["people"][path[i]]
            box = person["box"]
            choices = []
            for index, candidate in enumerate(poses[j]["people"]):
                rect = candidate["box"]
                if (iou(box, rect) >= .42 and
                        abs(box[3]-rect[3]) < .16*scale(person)):
                    choices.append((iou(box, rect), index, rect))
            if not choices:
                break
            _, index, rect = max(choices)
            if any(iou(rect, candidate) < .55 for _, _, candidate in choices):
                break
            if any(iou(other["box"], rect) > .42 and iou(other["box"], box) < .55
                   for other in poses[i]["people"]):
                break
            path[j] = index
            i = j
    return path


def same_track(poses, path, wide):
    """Link the enlarged view to an independently followed body on the court."""
    anchors = {}
    for i, j in path.items():
        frame = poses[i]
        k = min(range(len(wide)), key=lambda a: abs(wide[a]["t"]-frame["t"]))
        if abs(wide[k]["t"]-frame["t"]) > .01:
            continue
        box = frame["people"][j]["box"]
        matches = [l for l, p in enumerate(wide[k]["people"]) if iou(box, p["box"]) >= .50]
        if len(matches) == 1:
            anchors[k] = matches[0]
    if len(anchors) < 3:
        return {}
    middle = sorted(anchors)[len(anchors)//2]
    linked = follow(wide, middle, anchors[middle])
    if len(linked.items() & anchors.items()) < max(3, .65*len(anchors)):
        return {}
    return linked


def second_view(poses, wide, point, side, net, orange):
    """Look through a short occlusion using the arms in a closer view."""
    stamp = point["time_s"]
    options = []
    for i, frame in enumerate(poses):
        if abs(frame["t"]-stamp) > .17:
            continue
        for j, p in enumerate(frame["people"]):
            distance = gap(p, point, "arm")
            if distance <= .23:
                options.append((distance+.4*abs(frame["t"]-stamp), i, j))
    used = set()
    for cost, i, j in sorted(options):
        if (i, j) in used or cost > .265:
            continue
        path = extend(poses, follow(poses, i, j))
        if len(path) < 5 or used.intersection(path.items()):
            continue
        track = [(poses[k]["t"], poses[k]["people"][l]) for k, l in path.items()]
        hits = sum(path.get(k) == l for _, k, l in options)
        if hits < 2 or not on_side(track, side, net) or drifting(track, point):
            continue
        used.update(path.items())
        counts = votes(poses, path, orange)
        label = identity(counts)
        linked = same_track(poses, path, wide) if wide else {}
        if linked:
            peers = votes(wide, linked, orange)
            other = identity(peers)
            if label == "unknown" and other != "unknown" and not (
                    counts["number51"] >= 2 or counts["number57"]+counts["other"] >= 2):
                counts, label = peers, other
            elif other != "unknown" and other != label:
                label = "unknown"
        yield dict(player=label, part="arm", distance=round(cost, 4), near_frames=hits,
                   frames=len(path), time_s=poses[i]["t"], box=poses[i]["people"][j]["box"],
                   votes=counts, matched_frames=len(linked))


def resolve(poses, point, side, net, orange, zoom):
    """Only revisit an unresolved limb or identity. No reclassification of a tie."""
    result = attribute(poses, point, side, net, orange)
    if result["reason"] not in ("no_limb", "identity") or result["part"] == "foot":
        return result
    options = list(second_view(zoom(), poses, point, side, net, orange))
    if not options:
        return result
    best = options[0]
    if len(options) > 1 and options[1]["distance"] < best["distance"]+.07:
        return dict(player="unknown", part=None, reason="competing")
    if best["player"] == "unknown":
        return result
    if result["reason"] == "identity" and iou(result["box"], best["box"]) < .35:
        return dict(player="unknown", part=None, reason="competing")
    return dict(best, reason="second_view")
