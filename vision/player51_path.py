"""Offline, single-target localization from the personal detector's proposals."""

import argparse
import csv
import json
import math
from pathlib import Path


def distance(a, b):
    """Displacement and change in apparent height, in units of player height."""
    x, y, r, s = a["box"]
    u, v, w, z = b["box"]
    return math.hypot(x+r-u-w, y+s-v-z, (s-y)-(z-v)) / (s-y+z-v)


def transition(a, b, dt):
    if a is None or b is None:
        return 0 if a is b else -.65
    d = distance(a, b)
    return .28 - min(2.4, .14*(d/dt)**2 + .75*d)


def decode(times, states):
    """Max-score path with one explicit missing state at each time."""
    scores, links = [], []
    for i, candidates in enumerate(states):
        next_scores, prev = [], []
        for c in candidates:
            best, pointer = 0, 0
            if i:
                dt = times[i]-times[i-1]
                best, pointer = max((value + transition(p, c, dt), j)
                                    for j, (p, value) in enumerate(zip(states[i-1], scores)))
            next_scores.append(best + (3.5*c["direct_confidence"] - .38 if c else 0))
            prev.append(pointer)
        scores = next_scores
        links.append(prev)
    k = max(range(len(scores)), key=scores.__getitem__)
    path = []
    for candidates, prev in zip(reversed(states), reversed(links)):
        path.append(candidates[k])
        k = prev[k]
    return path[::-1]


def bridge(i, times, path):
    """Interpolate only short, bounded gaps. Never bootstrap from another estimate."""
    left = next((j for j in range(i-1, max(-1, i-4), -1) if path[j]), None)
    right = next((j for j in range(i+1, min(len(times), i+4)) if path[j]), None)
    if left is None or right is None:
        return None
    a, b = path[left], path[right]
    span = times[right]-times[left]
    if (span > 1.21 or distance(a, b) >= min(1.05, 1.3*span)
            or min(a["direct_confidence"], b["direct_confidence"]) < .18):
        return None
    w = (times[i]-times[left])/span
    return {"box": [x*(1-w)+y*w for x, y in zip(a["box"], b["box"])],
            "direct_confidence": 0.0}


def supported(i, times, path, candidates):
    """Require a decisive detection and a nearby second sighting on the path."""
    c = path[i]
    if c is None or c["direct_confidence"] < .72:
        return False
    if any(c["direct_confidence"] < p["direct_confidence"] + .2
           for p in candidates if p and p is not c):
        return False
    for j in (i-1, i+1):
        if 0 <= j < len(path) and abs(times[i]-times[j]) <= .51:
            p = path[j]
            if p and p["direct_confidence"] >= .55 and distance(c, p) < .65:
                return True
    return False


def personal_states(rows):
    states = []
    for row in rows:
        confidence = row["direct_confidence"]
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("invalid personal confidence")
        if confidence < .05:
            continue
        x, y, r, s = row["box"]
        if not all(map(math.isfinite, row["box"])) or x >= r or y >= s:
            raise ValueError("invalid player box")
        states.append(row)
    return states + [None]


def localize(times, candidate_sets):
    """Return one (proposal or None, marker allowed) per sample at 2–4 fps."""
    if (not times or len(times) != len(candidate_sets)
            or any(not math.isfinite(t) or t < 0 for t in times)
            or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError("expected ordered samples and one candidate set per time")
    output = []
    start = 0
    for end in range(1, len(times)+1):
        if end < len(times) and times[end]-times[end-1] <= .55:
            continue
        segment = times[start:end]
        states = [personal_states(rows) for rows in candidate_sets[start:end]]
        path = decode(segment, states)
        for i, c in enumerate(path):
            output.append((c or bridge(i, segment, path), supported(i, segment, path, states[i])))
        start = end
    return output


def needs_context(rows):
    """One direct proposal cannot be displaced, and high scores are protected."""
    candidates = personal_states(rows)[:-1]
    return not candidates or (len(candidates) > 1 and
                              max(c["direct_confidence"] for c in candidates) < .85)


def preserve(times, candidate_sets):
    """Retain every direct sighting. Look two frames each way only for conflicts or holes."""
    result = []
    for i, rows in enumerate(candidate_sets):
        primary = max(personal_states(rows)[:-1], key=lambda c: c["direct_confidence"],
                      default=None)
        if needs_context(rows):
            lo = max(0, i-2)
            path = localize(times[lo:i+3], candidate_sets[lo:i+3])
            j = i-lo
            c = path[j][0]
            if c and c["direct_confidence"] > 0:
                primary = c
            elif c and not primary and 0 < j < len(path)-1:
                left, right = path[j-1][0], path[j+1][0]
                if left and right and min(left["direct_confidence"], right["direct_confidence"]) >= .55:
                    primary = c
        result.append(primary)
    return result


def export(cache, output, preserve_direct=False):
    if cache["schema"] != "volleytag.dense-fused-candidates.v1":
        raise ValueError("expected dense player cache")
    times = cache["times"]
    result = localize(times, cache["candidate_sets"])
    if preserve_direct:
        # A retained proposal alone is never permission to draw a marker.
        result = [(c, marked and c is original)
                  for c, (original, marked) in zip(preserve(times, cache["candidate_sets"]), result)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "state", "source", "direct_confidence", "marker51",
                         "x1", "y1", "x2", "y2"])
        for t, (c, marker) in zip(times, result):
            if c is None:
                writer.writerow([t, "missing", "", "", 0, "", "", "", ""])
            else:
                score = c["direct_confidence"]
                writer.writerow([t, "visible", "direct" if score else "interpolated",
                                 score, int(marker), *c["box"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preserve-direct", action="store_true")
    args = parser.parse_args()
    export(json.loads(args.cache.read_text(encoding="utf-8")), args.output, args.preserve_direct)
