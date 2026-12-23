"""Offline trajectory proposals for player 51, using observed boxes only."""

import math
from dataclasses import dataclass

from route_player51_temporal import iou


@dataclass(frozen=True)
class State:
    row: dict
    x: float
    y: float
    height: float
    score: float


def state(row, score):
    x, y, right, bottom = row["box"]
    if not all(map(math.isfinite, row["box"])) or x >= right or y >= bottom:
        raise ValueError("invalid player box")
    return State(row, (x+right)/2, (y+bottom)/2, bottom-y, score)


def distance(a, b):
    return 2*math.hypot(a.x-b.x, a.y-b.y)/(a.height+b.height)


def candidates(group, direct, original):
    """Keep the original box first, combining overlapping readings without counting twice."""
    rows = [original] + ([direct] if direct is not None and direct is not original else [])
    rows.extend(group)
    states = []
    for row in rows:
        if any(iou(row["box"], s.row["box"]) >= .50 for s in states):
            continue
        score = 1.15 if row is original else 0.
        if row is direct:
            score += 1.25*direct["direct_confidence"]
        match = row
        if row is direct and group:
            other = max(group, key=lambda c: iou(row["box"], c["box"]))
            if iou(row["box"], other["box"]) >= .50:
                match = other
        shoe = match.get("shoe", 0.)
        score += 1.45*shoe
        number = row.get("number", match.get("number"))
        if number:
            if number[1] >= .95:
                score += 1.35
            elif max(number[2:]) >= .95 and shoe < .35:
                score -= 1.
        states.append(state(row, score))
    return states


def supported(path, times, i):
    """A smooth chain of unrelated players is not positive identification."""
    center = path[i]
    if center.score < 0:
        return False
    anchored = []
    for step in (-1, 1):
        j = i
        count = 0
        while 0 <= j+step < len(path) and abs(times[j+step]-times[i]) <= 1.2:
            dt = abs(times[j+step]-times[j])
            if distance(path[j], path[j+step]) > .12+1.65*dt:
                break
            j += step
            if path[j].score >= 1.25:
                count += 1
                if count == 2:
                    break
        anchored.append(count)
    if center.score >= .55:
        return sum(anchored) >= 1
    if not all(anchored):
        return False
    # No number or shoe at the middle frame: require agreement with the
    # positions on both sides, even if a different player passes close by.
    return turn(path[i-1], center, path[i+1],
                times[i]-times[i-1], times[i+1]-times[i-1]) <= .42


def travel(a, b, dt):
    """Scale by apparent body size and allow for jitter and uneven sampling."""
    d = distance(a, b)
    size = abs(math.log(a.height/b.height))
    return min(4., .32*(d/(.10+dt))**2 + 1.35*size)


def turn(a, b, c, dt, elapsed):
    """Error of the middle position relative to constant velocity."""
    weight = dt/elapsed
    dx = (b.x-a.x) - weight*(c.x-a.x)
    dy = (b.y-a.y) - weight*(c.y-a.y)
    error = 3*math.hypot(dx, dy)/(a.height+b.height+c.height)
    return min(2.4, .45*(error/(.09+.19*elapsed))**2)


def solve(times, states):
    """Viterbi on adjacent pairs. Each predecessor retains the incoming velocity."""
    if len(times) < 3:
        return [s[0].row for s in states]
    scores = [[a.score+b.score-travel(a, b, times[1]-times[0])
               for b in states[1]] for a in states[0]]
    links = []
    for i in range(2, len(times)):
        dt = times[i]-times[i-1]
        previous_dt = times[i-1]-times[i-2]
        next_scores, pointers = [], []
        for j, b in enumerate(states[i-1]):
            costs, origins = [], []
            for c in states[i]:
                values = [scores[k][j]-turn(a, b, c, previous_dt, dt+previous_dt)
                          for k, a in enumerate(states[i-2])]
                winner = max(range(len(values)), key=values.__getitem__)
                costs.append(values[winner]+c.score-travel(b, c, dt))
                origins.append(winner)
            next_scores.append(costs)
            pointers.append(origins)
        links.append(pointers)
        scores = next_scores
    left, right = max(((j, k) for j, row in enumerate(scores) for k in range(len(row))),
                      key=lambda pair: scores[pair[0]][pair[1]])
    indices = [right, left]
    for pointers in reversed(links):
        indices.append(pointers[indices[-1]][indices[-2]])
    path = [group[k] for group, k in zip(states, reversed(indices), strict=True)]
    return [s.row if s is states[i][0] or supported(path, times, i) else states[i][0].row
            for i, s in enumerate(path)]


def stabilize(times, groups, direct, original):
    """Run separately per camera and court side. Do not mask jumps by dropping detections."""
    if (not len(times) == len(groups) == len(direct) == len(original)
            or any(not math.isfinite(t) for t in times)
            or any(t >= u for t, u in zip(times, times[1:]))):
        raise ValueError("one set of observations per increasing time required")
    result = list(original)
    start = 0
    while start < len(times):
        if original[start] is None:
            start += 1
            continue
        end = start+1
        while end < len(times) and original[end] and times[end]-times[end-1] <= .75:
            end += 1
        if end-start >= 3:
            states = [candidates(groups[i], direct[i], original[i]) for i in range(start, end)]
            result[start:end] = solve(times[start:end], states)
        start = end
    return result
