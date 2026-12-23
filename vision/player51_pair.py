"""Paired offline assignment for players 51 and 57 on the same court side."""

import math
from dataclasses import dataclass

from player51_return import follow
from route_player51_temporal import iou


@dataclass(frozen=True, eq=False)
class Node:
    row: dict
    x: float
    y: float
    h: float
    primary: float
    partner: float
    prior: bool


def position(c, prior=False):
    x, y, u, v = c["box"]
    _, a, b, other = c.get("number", (1., 0., 0., 0.))
    shoe = c.get("shoe", 0.)
    direct = c.get("direct_confidence", 0.)
    # Near the net the other player's shoes can be inside the box.
    primary = 2.6*shoe+2*a+.55*direct-.36-1.6*b-1.15*other
    if prior:
        primary += 1.15
    partner = 1.65*b+.14-1.3*shoe-.30*a-.42*other-.25*direct
    return Node(c, (x+u)/2, y+.35*(v-y), v-y, primary, partner, prior)


def separation(a, b):
    return math.hypot(a.x-b.x, a.y-b.y)*2/(a.h+b.h)


def same(a, b):
    return (a is b or separation(a, b) < .17
            or iou(a.row["box"], b.row["box"]) >= .40)


def transition(a, b, dt):
    if a is None or b is None:
        return 0. if a is b else 2.7
    step = separation(a, b)
    return min(10., .33*(step/(.065+dt))**2 + 1.65*abs(math.log(a.h/b.h)))


def features(group, previous):
    rows = [position(previous, True)] if previous else []

    def strength(q):
        return max(q["shoe"], *q["number"][1:3], q["direct_confidence"])

    for c in sorted(group, key=strength, reverse=True):
        node = position(c)
        if all(separation(node, a) > .25 or iou(c["box"], a.row["box"]) < .62 for a in rows):
            rows.append(node)
    return rows


def options(group, previous):
    # Limit the joint state space to 70 pairs, including two independent absences.
    nodes = features(group, previous)
    a = sorted(nodes, key=lambda n: (n.prior, n.primary), reverse=True)[:6]
    b = sorted(nodes, key=lambda n: (n.partner + min(.55, n.h/500), n.h), reverse=True)[:9]
    return a+[None], b+[None]


def joint_path(times, frames):
    """Exact Viterbi on retained pairs. Disallow the same observation for both IDs."""
    history = []
    for i, (left, right) in enumerate(frames):
        emission = {(a, b): (a.primary if a else 0.)+(b.partner if b else 0.)
                    for a in left for b in right if not a or not b or not same(a, b)}
        if not i:
            scores = emission
            continue
        dt = times[i]-times[i-1]
        # Transitions are additive, so maximise over the previous 51 first.
        by_partner = {}
        for (u, v), score in scores.items():
            by_partner.setdefault(v, []).append((score, u))
        first = {}
        moves = {(u, a): transition(u, a, dt) for u in frames[i-1][0] for a in left}
        for v, source in by_partner.items():
            for a in left:
                first[a, v] = max(((score-moves[u, a], u) for score, u in source),
                                  key=lambda item: item[0])
        moves = {(v, b): transition(v, b, dt) for v in by_partner for b in right}
        links, scores = {}, {}
        for (a, b), reward in emission.items():
            v = max(by_partner, key=lambda v: first[a, v][0]-moves[v, b])
            best, u = first[a, v]
            links[a, b] = u, v
            scores[a, b] = best-moves[v, b]+reward
        history.append(links)
    pair = max(scores, key=scores.get)
    path = [pair]
    for links in reversed(history):
        pair = links[pair]
        path.append(pair)
    return path[::-1]


def signal(n, partner):
    if not n:
        return False
    q = n.row
    _, a, b, other = q.get("number", (1., 0., 0., 0.))
    shoe = q.get("shoe", 0.)
    if partner:
        return b >= .68 and shoe < .45
    return max(b, other) < .80 and (a >= .9 or shoe >= .78)


def supported(times, path, i, partner):
    if not path[i]:
        return False
    votes = []
    for direction in (-1, 1):
        j = i
        while 0 <= j+direction < len(path):
            j += direction
            t = abs(times[j]-times[i])
            if not path[j] or t > 2.4 or transition(path[j-direction], path[j],
                                                    abs(times[j]-times[j-direction])) > 1.45:
                break
            if signal(path[j], partner):
                votes.append(times[j]-times[i])
    if signal(path[i], partner):
        return any(abs(v) <= 2.+1e-6 for v in votes)
    if len(votes) < 2:
        return False
    return (min(votes) < 0 < max(votes) or sum(abs(v) <= 1.35+1e-6 for v in votes) >= 2)


def project(times, frames, path, i, peer):
    """Check a short gap from either visible endpoint without following 57."""
    guesses = []
    for side in (-1, 1):
        for j in range(i+side, len(path) if side > 0 else -1, side):
            if abs(times[j]-times[i]) > 1.8+1e-6:
                break
            c = path[j]
            if not signal(c, False) or not supported(times, path, j, False):
                continue
            seed = current = c.row
            # follow() takes descending indices. Reflect them for a past anchor.
            for offset in range(1, abs(j-i)+1):
                current = follow(lambda n: frames(j+side*n), 0, -offset, current, seed)
                if current is None:
                    break
            if current:
                candidate = position(current)
                if not same(candidate, peer):
                    guesses.append(candidate)
            break
    if not guesses or (len(guesses) > 1 and separation(*guesses) > .3):
        return None
    return guesses[0].row


def smooth_bridge(times, path, i):
    """Only trust anonymous observations between two coherent, visible 51 positions."""
    for side in (-1, 1):
        j = i
        while not signal(path[j], False):
            j += side
            if (not 0 <= j < len(path) or not path[j] or abs(times[i]-times[j]) > 1.2+1e-6
                    or separation(path[j], path[j-side]) > .30):
                return False
    return True


def segment(times, groups, rows, prior, images):
    frames = [options(g, q) for g, q in zip(groups, prior, strict=True)]
    left, right = zip(*joint_path(times, frames))
    result = []
    for i, (a, b, old) in enumerate(zip(left, right, prior, strict=True)):
        if not supported(times, right, i, True):
            b = None
        reason, chosen = "keep", old
        if b and old and same(position(old), b):
            if (signal(position(old), False) or rows[i]["phase"] == "serve_setup"
                    or rows[i]["reason"] in ("review_exit", "exit", "edge_recovery")):
                b = None
            elif signal(a, False) and supported(times, left, i, False):
                chosen, reason = a.row, "separated"
            else:
                chosen = project(times, images, left, i, b) if images else None
                if chosen and a and separation(position(chosen), a) < .20:
                    chosen, reason = a.row, "separated"
                elif chosen:
                    reason = "projected"
                elif (a and supported(times, left, i, False)
                      and smooth_bridge(times, left, i)):
                    chosen, reason = a.row, "separated"
                else:
                    reason = "uncertain"
        result.append(dict(person=chosen, peer=b.row if b else None, status=reason))
    return result


def repair_inversions(times, pairs, rows, groups, prior):
    """Reassign a single outlier using both paths, including a third person's incursion."""
    result = list(pairs)
    for i in range(1, len(pairs)-1):
        trio = pairs[i-1:i+2]
        if (rows[i]["phase"] == "serve_setup"
                or rows[i]["reason"] in ("review_exit", "exit", "edge_recovery")
                or any(not p["person"] or not p["peer"] for p in trio)):
            continue
        weight = (times[i]-times[i-1])/(times[i+1]-times[i-1])
        pool = [position(pairs[i][key]) for key in ("person", "peer")]
        pool.extend(features(groups[i], prior[i]))

        def choices(key, current):
            left, right = (position(p[key]) for p in (trio[0], trio[2]))
            if separation(left, right) > .65:
                return [(0., current)]
            expected = position(dict(box=[x+(y-x)*weight for x, y in
                                          zip(left.row["box"], right.row["box"], strict=True)]))
            def cost(n):
                return separation(expected, n) + .25*abs(math.log(n.h/expected.h))
            before = cost(current)
            return [(before, current)] + [(cost(n), n) for n in pool
                                          if cost(n) <= .30 and cost(n)+.18 < before]

        left = choices("person", pool[0])
        right = choices("peer", pool[1])
        _, a, b = min(((x+y, u, v) for x, u in left for y, v in right if not same(u, v)),
                      key=lambda option: option[0])
        if a is not pool[0] or b is not pool[1]:
            status = "realigned" if a is not pool[0] else pairs[i]["status"]
            result[i] = dict(person=a.row, peer=b.row, status=status)
    return result


def track(data, rows, proposals, images=None, *, realign=True):
    """Preserve the previous 51 unless a supported 57 track contests that box."""
    times, groups = data["times"], data["groups"]
    if (not times or not len(times) == len(groups) == len(rows) == len(proposals)
            or any(t < 0 or not math.isfinite(t) for t in times)
            or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError("one proposal per increasing timestamp required")
    start, result, cuts = 0, [], set(data["cuts"])
    prior = [q["person"] for q in proposals]
    for i in range(1, len(times)+1):
        if i == len(times) or i in cuts or times[i]-times[i-1] > .5:
            local = (lambda j: images(start+j)) if images else None
            part = segment(times[start:i], groups[start:i], rows[start:i], prior[start:i], local)
            if realign:
                part = repair_inversions(times[start:i], part, rows[start:i],
                                         groups[start:i], prior[start:i])
            result.extend(part)
            start = i
    for pair, previous in zip(result, proposals, strict=True):
        if pair["status"] == "keep" and previous["status"] == "review_57":
            pair["status"] = "review_57"
    return result
