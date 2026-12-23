"""Offline visibility and serve preparation for player 51, after the motion pass."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

import player51_number as jersey
import player51_shoe_net as shoe
from evaluate_player51_trajectory import read_box
from player51_flow import COORDS, load_models
from player51_team import other_half, validate_line
from player51_trajectory import distance, state
from route_player51_temporal import iou


def shift(a, b):
    return distance(state(a, 0.), state(b, 0.))


def strong(c):
    if not c:
        return False
    _, number, rival, other = c["number"]
    return (c["shoe"] >= .75 or number >= .95 or
            (c["direct_confidence"] >= .60 and max(rival, other) < .85))


def blocked(c):
    return max(c["number"][2:]) > .9 and c["shoe"] < .35


def identified(c):
    """Direct detector confidence alone cannot resolve a competing identity."""
    return c is not None and (c["shoe"] >= .75 or c["number"][1] >= .95)


def behind(c, line, side):
    if not line:
        return False
    a, b, u, v = line
    s = state(c, 0.)
    part = (s.x-a)/(u-a)
    depth = (c["box"][3]-(b+part*(v-b)))/s.height
    if side == "far":
        depth = -depth
    return -.04 < part < 1.04 and -.14 <= depth <= .65


def yellow_ball(frame, box):
    """Compact yellow patch by the torso, weak evidence only."""
    import cv2

    x, y, u, v = box
    h = v-y
    mid = (x+u)/2
    crop = frame[max(0, round(y-.20*h)):round(y+.85*h),
                 max(0, round(mid-.46*h)):round(mid+.46*h)]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (18, 110, 125), (38, 255, 255))
    for _, _, w, height, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if (.04*h <= max(w, height) <= .26*h and min(w, height) >= .025*h
                and area >= max(5, .0017*h*h) and area >= .3*w*height):
            return True
    return False


def observations(frame, candidates, original, side, net, end, models, known=None):
    """Read each unique box once. Reuse any available, exact crop scores."""
    h, w = frame.shape[:2]
    unique = {}
    for c in candidates:
        box = c["box"]
        x, y, u, v = box
        if not (0 <= x < u <= w and 0 <= y < v <= h):
            raise ValueError("invalid candidate box")
        if v-y >= .055*h and u-x >= 5 and not other_half(box, side, net):
            unique[tuple(box)] = dict(box=box, direct_confidence=c["direct_confidence"])
    if original:
        x, y, u, v = original["box"]
        if not (0 <= x < u <= w and 0 <= y < v <= h):
            raise ValueError("position outside source frame")
        key = tuple(original["box"])
        unique.setdefault(key, dict(box=original["box"], direct_confidence=0.))
    for key, c in unique.items():
        prev = (known or {}).get(key, {})
        for field in ("number", "shoe"):
            if field in prev:
                c[field] = prev[field]
    for name, module, model in zip(("shoe", "number"), (shoe, jersey), models, strict=True):
        todo = [q for q in unique.values() if name not in q]
        values = module.predict(model, [module.patch(frame, c["box"]) for c in todo])
        for c, val in zip(todo, values, strict=True):
            c[name] = val
    for c in unique.values():
        c["deep"] = behind(c, end, side)
        c["ball"] = c["deep"] and yellow_ball(frame, c["box"])
    return list(unique.values()), unique[tuple(original["box"])] if original else None


def sample(video, cache, path, side, net, end, models, *, known=None):
    """Read sequentially on dense stretches, seeking only at long gaps."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video))
    times = cache["times"]
    groups, trace, cuts, people = [], [], set(), []
    try:
        width, height, fps = (cap.get(k) for k in (3, 4, 5))
        if not cap.isOpened() or not 1 <= fps <= 120:
            raise ValueError("invalid video")
        net = validate_line(net, width, height)
        if end:
            end = validate_line(end, width, height)
        previous, cursor = None, None
        for i, (t, group, box) in enumerate(zip(times, cache["candidate_sets"], path, strict=True)):
            target = round(t*fps)
            if cursor is None or target-cursor > fps:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, target) or round(cap.get(1)) != target:
                    raise ValueError("cannot seek to window")
                cursor = target
            if target < cursor:
                raise ValueError("overlapping source frames")
            while cursor < target:
                if not cap.grab():
                    raise ValueError("unexpected end of video")
                cursor += 1
            ok, frame = cap.read()
            if not ok:
                raise ValueError("cannot decode frame")
            cursor += 1
            small = cv2.resize(frame, (48, 27), interpolation=cv2.INTER_AREA)
            if previous is not None and np.mean(cv2.absdiff(previous, small)) > 38:
                cuts.add(i)
            previous = small
            people.append([c for c in group if c["source"] in ("generic", "both")])
            group, current = observations(frame, group, box, side, net, end, models,
                                          known[i] if known is not None else None)
            groups.append(group)
            trace.append(current)
    finally:
        cap.release()
    return dict(times=times, groups=groups, trace=trace, cuts=sorted(cuts),
                size=(width, height), people=people)


def in_front(c, others):
    """A distinct, lower person on screen covers the torso or most of the legs."""
    x, y, u, v = c["box"]
    h = v-y
    for other in others:
        a, b, r, s = other["box"]
        fraction = (min(u, r)-max(x, a))/(u-x)
        if (s > v+.12*h and s-b > .65*h and iou(c["box"], other["box"]) < .45
                and ((fraction > .20 and b < y+.66*h) or (fraction > .72 and b < y+.81*h))):
            return True
    return False


def service(times, groups, trace):
    """Link repeated ball and identity observations in a stationary service area."""
    seeds = []
    for i, group in enumerate(groups):
        options = [c for c in group if c["deep"] and c["ball"] and not blocked(c)
                   and (strong(c) or (trace[i] and shift(trace[i], c) < .20))]
        if not options:
            continue
        best = max(options, key=lambda c: (strong(c), c["direct_confidence"], c["number"][1]))
        if (not seeds or times[i]-times[seeds[-1][-1][0]] > 1.4
                or shift(best, seeds[-1][-1][1]) > .65):
            seeds.append([])
        seeds[-1].append((i, best))
    for cluster in seeds:
        first, last = cluster[0][0], cluster[-1][0]
        if (len(cluster) < 3 or times[last]-times[first] < .39
                or sum(strong(c) for _, c in cluster) < 2
                or sum(c["shoe"] >= .75 or c["number"][1] >= .90 for _, c in cluster) < 2):
            continue
        centre = {"box": [median(col) for col in zip(*(c["box"] for _, c in cluster))]}
        # A player with the ball can be a different server. Repeated, independent
        # evidence of 51 elsewhere vetoes the entire attribution.
        conflicts = sum(any(shift(q, centre) > .85 and q["shoe"] >= .85
                            and (q["number"][1] >= .75 or q["direct_confidence"] >= .55)
                            for q in groups[i]) for i in range(first, last+1))
        if conflicts >= 2:
            continue
        for i in range(max(first-2, 0), last+1):
            plausible = [c for c in groups[i] if c["deep"] and shift(c, centre) < .53
                         and not blocked(c)]
            best = min(plausible, key=lambda c: shift(c, centre)-.18*strong(c)-.25*c["number"][1],
                       default=None)
            if i < first and (times[first]-times[i] > .45 or not best
                              or max(best["shoe"], best["number"][1]) < .90):
                continue
            yield i, best, centre


def leaving(history, size):
    """Require movement into a frame boundary. Cropped feet alone are insufficient."""
    width, height = size
    a, b = state(history[0], 0.), state(history[-1], 0.)
    x, y, u, v = b.row["box"]
    return ((x < .025*width and a.x-b.x > .22*a.height)
            or (u > .975*width and b.x-a.x > .22*a.height)
            or (v > .97*height and y > .48*height and
                (b.y-a.y > .14*a.height or y-a.row["box"][1] > .21*a.height)))


def follow_edge(times, groups, trace, size):
    """Reconstruct a short approach to the boundary from observed candidates."""
    width, height = size
    for i in range(3, len(trace)):
        recent = trace[max(0, i-4):i]
        history = recent[-3:]
        if (not all(history) or not any(strong(c) for c in recent)
                or any(shift(a, b) > .55 for a, b in zip(recent, recent[1:]) if a)
                or (trace[i] and shift(trace[i-1], trace[i]) <= .55)):
            continue
        first, last = state(history[0], 0.), state(history[-1], 0.)
        x, _, u, v = history[-1]["box"]
        if min(x, width-u, height-v) > last.height:
            continue
        vx = (last.x-first.x)/2
        vy = (history[-1]["box"][1]-history[0]["box"][1])/2
        bottom = v > .87*height and vy > .025*last.height
        if not ((x < last.height and vx < -.045*last.height)
                or (width-u < last.height and vx > .045*last.height) or bottom):
            continue
        trail = history.copy()
        for j in range(i, len(trace)):
            if times[j]-times[i] > 1.6 + 1e-6:
                break
            prev = state(trail[-1], 0.)

            def cost(c):
                s = state(c, 0.)
                error = math.hypot(s.x-prev.x-vx, c["box"][1]-prev.row["box"][1]-vy)
                return error/max(prev.height, last.height) - .10*strong(c) - .08*c["direct_confidence"]

            options = [c for c in groups[j] if not blocked(c) and
                       .44 < state(c, 0.).height/prev.height < 1.7]
            best = min(options, key=cost, default=None)
            if not best or cost(best) > .27:
                break
            trail.append(best)
        # A cropped torso can lose both visual cues as it passes the camera.
        # Require the top to descend while the feet remain clipped.
        tip = state(trail[-1], 0.)
        cropped = (bottom and tip.row["box"][3] > .96*height
                   and tip.height < .75*last.height
                   and tip.row["box"][1] > last.row["box"][1]+.20*last.height)
        if (len(trail) > 3 and leaving(trail[-4:], size)
                and (cropped or len(trail) < 6 or any(strong(c) for c in trail[3:]))):
            yield i, trail[3:]


def returning(times, trace, i, size):
    """Look ahead through a continuous entry, including initially cropped clothing."""
    c = trace[i]
    if not c or blocked(c):
        return False
    x, _, u, v = c["box"]
    edge = x < .04*size[0] or u > .96*size[0] or v > .96*size[1]
    vote = strong if edge else identified
    if not edge and not identified(c):
        return False
    votes = int(vote(c))
    for j in range(i+1, len(trace)):
        next_box = trace[j]
        if (times[j]-times[i] > 1.65 or not next_box or blocked(next_box)
                or shift(trace[j-1], next_box) > .65):
            break
        votes += int(vote(next_box))
        if votes >= 2:
            return True
    return False


def outside(times, trace, size, recovered):
    """Follow a departure until renewed evidence, a shot boundary, or the timeout."""
    departure = None
    for i, c in enumerate(trace):
        if departure is not None:
            elapsed = times[i]-times[departure]
            if elapsed > 6. or returning(times, trace, i, size):
                departure = None
            else:
                # Missing candidates at the edge do not prove immediate disappearance.
                yield i, elapsed < .5
                continue
        if i < 3 or i+1 == len(times):
            continue
        history = trace[i-3:i+1]
        if not all(history) or not leaving(history, size):
            continue
        if i not in recovered and (not any(strong(q) for q in history)
                                   or any(shift(a, b) > .60 for a, b in zip(history, history[1:]))):
            continue
        nxt = trace[i+1]
        if nxt and shift(c, nxt) < .65:
            continue
        departure = i


def bridge(times, groups, trace):
    """Search only observed boxes between two visually supported endpoints."""
    anchors = [i for i, c in enumerate(trace) if strong(c) and not blocked(c)]
    for left, right in zip(anchors, anchors[1:]):
        a, b = trace[left], trace[right]
        if right == left+1 or times[right]-times[left] > 1.6 or shift(a, b) > .75:
            continue
        for i in range(left+1, right):
            w = (times[i]-times[left])/(times[right]-times[left])
            expected = {"box": [(1-w)*x+w*y for x, y in zip(a["box"], b["box"])]}
            old = trace[i]
            if old and shift(old, expected) < .50:
                continue
            options = [q for q in groups[i] if shift(q, expected) < .34 and not blocked(q)
                       and .64 < state(q, 0.).height/state(expected, 0.).height < 1.50]
            best = min(options, key=lambda q: shift(q, expected)-.12*strong(q), default=None)
            yield i, best, expected


def segment(times, groups, trace, size, people):
    result = list(trace)
    phase = ["unknown"]*len(trace)
    reason = ["keep"]*len(trace)
    visibility = ["tracked" if q else "unknown" for q in trace]
    for i, c in enumerate(trace):
        if c and in_front(c, people[i]):
            visibility[i] = "occluded"
    for i, best, centre in service(times, groups, trace):
        phase[i] = "serve_setup"
        old = trace[i]
        if old and shift(centre, old) < .50:
            continue
        explicit = best and max(best["shoe"], best["number"][1]) >= .90
        conflict = old and (old["shoe"] >= .70 or old["number"][1] >= .90)
        if best and not conflict and (explicit or (not strong(old) and (strong(best) or best["ball"]))):
            result[i], reason[i] = best, "serve_recovery"
            visibility[i] = "occluded" if in_front(best, people[i]) else "tracked"
        else:
            visibility[i] = "occluded" if in_front(centre, people[i]) else "unknown"
            reason[i] = "review"
    for i, best, expected in bridge(times, groups, trace):
        if phase[i] == "serve_setup":
            continue
        covered = in_front(expected, people[i])
        if best and best["deep"] and not identified(best):
            reason[i] = "review"
        elif best and (strong(best) or covered):
            result[i], reason[i] = best, "recovery"
            visibility[i] = "occluded" if covered else "tracked"
        elif covered:
            visibility[i], reason[i] = "occluded", "review"
    for start, trail in follow_edge(times, groups, trace, size):
        for i, c in enumerate(trail, start):
            if reason[i] != "keep" or phase[i] != "unknown" or trace[i] == c:
                continue
            result[i], reason[i] = c, "edge_recovery"
            visibility[i] = "tracked"
    recovered = {i for i, why in enumerate(reason) if why == "edge_recovery"}
    for i, uncertain in outside(times, result, size, recovered):
        if phase[i] == "serve_setup" or identified(result[i]) or i in recovered:
            visibility[i], reason[i] = "unknown", "review"
            continue
        result[i] = None
        reason[i], visibility[i] = ("review_exit", "unknown") if uncertain else ("exit", "outside")
    return [dict(person=c, visibility=v, phase=f, reason=r)
            for c, v, f, r in zip(result, visibility, phase, reason, strict=True)]


def classify(times, groups, trace, cuts, size, people=None):
    """No linking across changes of view, explicit restarts or time gaps."""
    people = groups if people is None else people
    if (not len(times) == len(groups) == len(trace) == len(people) or not times
            or any(t < 0 or not math.isfinite(t) for t in times)
            or any(t >= u for t, u in zip(times, times[1:]))):
        raise ValueError("expected one group per increasing timestamp")
    breaks = set(cuts)
    result, start = [], 0
    for i in range(1, len(times)+1):
        if i == len(times) or i in breaks or times[i]-times[i-1] > .5:
            result.extend(segment(times[start:i], groups[start:i], trace[start:i], size,
                                  people[start:i]))
            start = i
    return result


FIELDS = ["context_visibility", "context_phase", "context_reason",
          *("context_"+field for field in COORDS)]
RETURN_FIELDS = ["return_status", *("return_"+field for field in COORDS)]
PAIR_FIELDS = ["pair_status", *(f"pair{number}_{field}" for number in (51, 57) for field in COORDS)]


def annotate(video, cache, source, output, side, net, end, models, *, recover=False, pair=False):
    if output.exists():
        raise FileExistsError(output)
    if side not in ("near", "far"):
        raise ValueError("specify one court side per clip")
    if (cache.get("schema") != "volleytag.dense-fused-candidates.v1"
            or video.resolve() != Path(cache["video"]).resolve()):
        raise ValueError("expected the original dense cache and video")
    with source.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = reader.fieldnames or []
    required = ["time_s", "flow_motion", *("flow_"+name for name in COORDS)]
    if (not rows or not set(required).issubset(fields)
            or set(FIELDS+RETURN_FIELDS+PAIR_FIELDS).intersection(fields)):
        raise ValueError("expected a fresh player51_flow CSV")
    if len(set(fields)) != len(fields) or any(None in r or None in r.values() for r in rows):
        raise ValueError("malformed CSV")
    times = cache["times"]
    if (len(times) != len(rows) or len(times) != len(cache["candidate_sets"])
            or any(t < 0 or not math.isfinite(t) or t != float(r["time_s"])
                   for t, r in zip(times, rows))
            or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError("CSV and cache must cover the same increasing times")
    path = [read_box(row, "flow_") for row in rows]
    data = sample(video, cache, path, side, net, end, models)
    # A start following a gap is automatic in the motion CSV. A restart
    # between two present frames is explicit and must interrupt the analysis.
    data["cuts"].extend(i for i, row in enumerate(rows)
                        if i and path[i-1] and row["flow_motion"] == "start")
    results = classify(**data)
    pairs = [None]*len(rows)
    if pair:
        import player51_pair
        import player51_return

        with player51_return.video_frames(video, data) as frame:
            proposals = player51_return.recover(data, results, frame)
            pairs = player51_pair.track(data, results, proposals, frame)
    elif recover:
        from player51_return import recover_video

        proposals = recover_video(video, data, results)
    else:
        proposals = [None]*len(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields+FIELDS+(RETURN_FIELDS if recover or pair else [])
                        +(PAIR_FIELDS if pair else []))
        for row, res, proposal, joint in zip(rows, results, proposals, pairs, strict=True):
            box = res["person"]["box"] if res["person"] else [""]*4
            values = [*row.values(), res["visibility"], res["phase"], res["reason"], *box]
            if proposal:
                new_box = proposal["person"]["box"] if proposal["person"] else [""]*4
                values.extend([proposal["status"], *new_box])
            if joint:
                values.append(joint["status"])
                for player in ("person", "peer"):
                    values.extend(joint[player]["box"] if joint[player] else [""]*4)
            writer.writerow(values)
    if pair:
        return Counter(joint["status"] for joint in pairs)
    if recover:
        return Counter(proposal["status"] for proposal in proposals)
    return Counter(res["reason"] for res in results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--side", choices=["near", "far"], required=True)
    parser.add_argument("--net-floor", type=float, nargs=4, required=True)
    parser.add_argument("--end-line", type=float, nargs=4, help="visible back line for serve setup")
    parser.add_argument("--recover", action="store_true", help="append offline return proposals")
    parser.add_argument("--pair", action="store_true",
                        help="include --recover, track both players and check isolated swaps")
    parser.add_argument("--shoe-model", type=Path, required=True)
    parser.add_argument("--number-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = load_models(args.shoe_model, args.number_model)
    cache = json.loads(args.cache.read_text(encoding="utf-8"))
    print(dict(annotate(args.video, cache, args.csv, args.output, args.side,
                        args.net_floor, args.end_line, models, recover=args.recover, pair=args.pair)))


if __name__ == "__main__":
    main()
