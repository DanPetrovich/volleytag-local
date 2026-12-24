"""Follow the receiving arms to a readable number when two-sided tracking fails."""

from first_receiver import arm_distance, tracked_box, turns
from receiver_gap import compatible, distance, height


def nearest(frame, rect, dt):
    choices = sorted((distance(rect, p["box"]), j) for j, p in enumerate(frame["people"])
                     if height(p["box"]) >= 28 and compatible(rect, p["box"], dt))
    if not choices or (len(choices) > 1 and choices[1][0]-choices[0][0] < .07):
        return None
    return choices[0][1]


def follow(poses, i, j):
    """Short, reciprocal links only. Skip uncertain frames and stop at a long gap."""
    path = {i: j}
    for step in (-1, 1):
        a, b = i, j
        for k in range(i+step, len(poses) if step == 1 else -1, step):
            dt = abs(poses[k]["t"]-poses[a]["t"])
            if dt > .125:
                break
            rect = poses[a]["people"][b]["box"]
            nxt = nearest(poses[k], rect, dt)
            if nxt is None:
                continue
            if nearest(poses[a], poses[k]["people"][nxt]["box"], dt) != b:
                break
            path[k] = nxt
            a, b = k, nxt
    return path


def support(poses, stamp, x, y):
    for i, frame in enumerate(poses):
        dt = abs(frame["t"]-stamp)
        if dt > .105:
            continue
        for j, p in enumerate(frame["people"]):
            gap = arm_distance(p, x, y)
            if gap <= .19:
                yield gap+.4*dt, i, j


def contact(poses, hands):
    """Require the same pair of arms near the ball in two frames. Reject competing hands."""
    hands = [row for row in hands if row[0] <= .19]
    if len(hands) < 2:
        return None
    cost, i, j = min(hands)
    path = follow(poses, i, j)
    if any(path.get(k) != q for _, k, q in hands):
        return None
    if not any(.02 <= abs(poses[i]["t"]-poses[k]["t"]) <= .105 for _, k, _ in hands):
        return None
    return cost, i, path


def identity(poses, readings, path, track, offset):
    """Look for the receiver and a separate, tracked number 51 in the same frames."""
    own, rivals, conflict = [], [], False
    for i, j in sorted(path.items()):
        frame, scores = poses[i], readings[i]
        rect, score = frame["people"][j]["box"], scores[j]
        numbered = score is not None and score[1] >= .95
        conflict |= numbered
        ref = tracked_box(track, offset, frame["t"])
        if not ref or height(ref) < 28:
            continue
        gap = distance(rect, ref)
        if numbered and gap <= .28:
            own.append((i, j))
        if gap < .36:
            continue
        for k, (p, other) in enumerate(zip(frame["people"], scores, strict=True)):
            box = p["box"]
            if (j != k and other and other[1] >= .95 and distance(box, ref) <= .25
                    and .55 <= height(box)/height(ref) <= 1.65 and distance(rect, box) > .40):
                rivals.append((i, k))

    def repeated(matches):
        for i, j in matches:
            chain = follow(poses, i, j)
            times = [poses[k]["t"] for k, q in matches if chain.get(k) == q]
            if len(times) >= 3 and times[-1]-times[0] >= .075:
                return [times[0], times[-1]]
        return None

    elsewhere = repeated(rivals)
    if elsewhere and not conflict:
        return "other", elsewhere
    here = repeated(own)
    if here and not elsewhere:
        return "target", here
    return None


def resolve(samples, poses, readings, track, offset, hit, prior):
    if prior["receiver"] != "unknown" or not poses:
        return prior
    box = tracked_box(track, offset, hit["time_s"])
    if not box or height(box) < 28:
        return prior
    candidates, nearby = [], False
    for t, x, y in turns(samples, hit, height(box)):
        if candidates and t > candidates[0][0]+.10:
            break
        # A second player in the background may overlap a hand in projection.
        # Veto an alternative if it could be the tracked player at this bend.
        hands = list(support(poses, t, x, y))
        for _, i, j in hands:
            frame = poses[i]
            ref = tracked_box(track, offset, frame["t"])
            score = readings[i][j]
            if (score and score[1] >= .95) or (ref and distance(frame["people"][j]["box"], ref) <= .28):
                nearby = True
        match = contact(poses, hands)
        if match:
            candidates.append((t, *match))
    if not candidates:
        return prior
    t, _, i, path = min(candidates, key=lambda a: a[1])
    if any(path.get(k) != other[k] for _, _, k, other in candidates):
        return prior
    result = identity(poses, readings, path, track, offset)
    if not result:
        return prior
    receiver, stamps = result
    if receiver == "other" and nearby:
        return prior
    return dict(receiver=receiver, reserve=receiver == "other", reason="actor_"+receiver,
                time_s=round(t, 6), box=poses[i]["people"][path[i]]["box"],
                sightings=stamps, previous=prior["reason"])
