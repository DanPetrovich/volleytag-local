"""Experimental orange-shoe tracking for one player. Keep both candidates for review."""

import argparse
import csv
import json
import math
from pathlib import Path

from route_player51_temporal import iou


def observe(frame, candidate, side):
    """Measure compact coral/orange highlights relative to the local court in BGR."""
    import numpy as np

    if side not in ("near", "far"):
        raise ValueError("specify the side occupied by player 51")
    x, y, right, bottom = candidate["box"]
    height, width = frame.shape[:2]
    h, w = bottom-y, right-x
    if (h < .075*height or w <= 0 or not .07*width < (x+right)/2 < .94*width
            or not (.21 <= bottom/height <= .61 if side == "far" else .44 <= bottom/height <= 1.02)):
        return None
    torso = frame[max(0, round(y+.22*h)):round(y+.65*h),
                  max(0, round(x+.15*w)):round(right-.15*w)]
    if not torso.size or np.mean(torso.max(axis=2) < 105) < .20:
        return None
    start, end = max(0, round(bottom-.14*h)), min(height, round(bottom+.04*h))
    left, stop = max(0, round(x-.035*h)), min(width, round(right+.035*h))
    pad = round(.30*h)
    floor = np.concatenate((frame[start:end, max(0, left-pad):left],
                            frame[start:end, stop:stop+pad]), axis=1)
    feet = frame[start:end, left:stop]
    shoe = 0.
    if feet.size and floor.size and .27*height < bottom:
        def color(patch):
            b, g, r = patch.astype("float32").transpose(2, 0, 1)
            return r-g-.55*np.maximum(g-b, 0)

        baseline = max(-10., float(np.median(color(floor))))
        red = color(feet)
        b, g, r = feet.astype("float32").transpose(2, 0, 1)
        mask = (red > max(12, baseline+15)) & (r > 170) & (r-b > 13) & (b > 63) & (g > 102)
        power = np.clip((red-baseline-10)/29., 0, 1)
        blue, green, red = torso.astype("float32").transpose(2, 0, 1)
        stripe = np.mean((green-blue > 18) & (green > red))
        kit = .6 + .4*min(1., stripe/.08)
        shoe = float(kit*min(1., float(np.mean(mask*power))/.065))
    return dict(box=candidate["box"], shoe=shoe,
                direct_confidence=candidate["direct_confidence"], source=candidate["source"])


def affinity(a, b, dt):
    """Decay support with time, motion in body heights, and change in scale."""
    x, y, u, v = a["box"]
    l, t, r, s = b["box"]
    h, k = v-y, s-t
    scale = abs(math.log(h/k))
    shift = math.hypot((x+u)-(l+r), (y+v)-(t+s))/(h+k)
    if scale > .45 or shift > min(.82, .13+1.6*dt):
        return 0.
    return math.exp(-.6*dt - 1.15*shift - scale)


def propagate(times, groups, sequence):
    """For every box keep the best recent path ending there, excluding its own vote."""
    support = [[] for _ in times]
    history = []
    for i in sequence:
        history = [j for j in history if abs(times[i]-times[j]) <= .75]
        for c in groups[i]:
            best = ()
            strength = 0.
            for j in history:
                for other, tail in zip(groups[j], support[j]):
                    weight = affinity(c, other, abs(times[i]-times[j]))
                    if not weight:
                        continue
                    observations = tail
                    if other["shoe"] >= .22:
                        observations = ((j, other["shoe"]),) + tail
                    votes = tuple((k, v*weight) for k, v in observations
                                  if abs(times[k]-times[i]) <= 1.45 and v*weight >= .055)
                    score = sum(v for _, v in votes)
                    if score > strength:
                        best, strength = votes, score
            support[i].append(best)
        history.append(i)
    return support


def track(times, groups):
    if (len(times) != len(groups) or any(not math.isfinite(t) for t in times)
            or any(t >= u for t, u in zip(times, times[1:]))):
        raise ValueError("one candidate list per increasing timestamp required")
    before = propagate(times, groups, range(len(times)))
    after = propagate(times, groups, reversed(range(len(times))))
    results = []
    for i, group in enumerate(groups):
        ranked = []
        for j, c in enumerate(group):
            other = before[i][j] + after[i][j]
            score = c["shoe"] + sum(v for _, v in other)
            votes = len(other) + int(c["shoe"] >= .22)
            ranked.append((score, votes, c))
        ranked.sort(key=lambda row: -row[0])
        score, votes, candidate = ranked[0] if ranked else (0., 0, None)
        second = next((v for v, _, c in ranked[1:] if iou(candidate["box"], c["box"]) < .3), 0.)
        margin = score-second
        if score < .36 or margin < .10 or (votes < 2 and candidate["shoe"] < .40):
            candidate = None
        results.append(dict(track=candidate, votes=votes, score=score, margin=margin))
    return results


def fuse(base, result):
    target = result["track"]
    if not target or result["votes"] < 2:
        return base
    if base and (iou(base["box"], target["box"]) >= .3 or
                 result["score"] < .85 + .9*base["direct_confidence"] or result["margin"] < .30):
        return base
    return target


def phases(times, results):
    """Report the shoe trajectory separately from the detector's fallback guesses."""
    last = None
    for i, (t, result) in enumerate(zip(times, results, strict=True)):
        target = result["track"]
        if not target or result["votes"] < 2:
            yield "tentative" if target else ("lost" if last else "search")
            continue
        if not last:
            yield "acquired"
        elif last[2] != i-1 or t-last[0] > .75 or not affinity(last[1], target, t-last[0]):
            yield "reacquired"
        else:
            yield "checked" if target["shoe"] >= .22 else "following"
        last = t, target, i


def scan(video, cache, side, output, *, shoe_model=None):
    """Read an unmodified fused cache. Never assign to, or overwrite, source track IDs."""
    import cv2

    if output.exists():
        raise FileExistsError(output)
    if side not in ("near", "far"):
        raise ValueError("specify the side occupied by player 51")
    if cache["schema"] != "volleytag.dense-fused-candidates.v1":
        raise ValueError("expected dense player cache")
    if not video.is_file() or video.resolve() != Path(cache["video"]).resolve():
        raise ValueError("expected the original local video")
    times = cache["times"]
    if not times or times[0] < 0:
        raise ValueError("expected nonnegative video times")
    if shoe_model is not None:
        from player51_shoe_net import load_model, rescore
        model = load_model(shoe_model)
    groups, direct = [], []
    cap = cv2.VideoCapture(str(video))
    try:
        for t, candidates in zip(times, cache["candidate_sets"], strict=True):
            if not math.isfinite(t) or not cap.set(cv2.CAP_PROP_POS_MSEC, t*1000):
                raise ValueError(f"could not seek to {t}")
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"could not decode frame at {t}")
            direct.append(max((c for c in candidates if c["direct_confidence"] >= .05),
                              key=lambda c: c["direct_confidence"], default=None))
            observations = (observe(frame, c, side) for c in candidates
                            if c["source"] in ("generic", "both"))
            group = [c for c in observations if c]
            if shoe_model is not None:
                group = rescore(model, frame, group)
            groups.append(group)
    finally:
        cap.release()
    results = track(times, groups)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "state", "source", "x1", "y1", "x2", "y2",
                         "phase", "votes", "score", "margin", "shoe",
                         "track_x1", "track_y1", "track_x2", "track_y2",
                         "direct_x1", "direct_y1", "direct_x2", "direct_y2", "review_alternative"])
        for t, base, result, phase in zip(times, direct, results, phases(times, results), strict=True):
            best = fuse(base, result)
            target = result["track"]
            blank = [""]*4
            writer.writerow([t, "visible" if best else "missing",
                             ("direct" if best is base else "shoes") if best else "",
                             *(best["box"] if best else blank), phase, result["votes"],
                             round(result["score"], 4), round(result["margin"], 4),
                             round(target["shoe"], 4) if target else "",
                             *(target["box"] if target else blank),
                             *(base["box"] if base else blank),
                             int(best is not None and best is not base)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--side", required=True, choices=["near", "far"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shoe-model", type=Path,
                        help="Use locally trained footwear CNN scores instead of the color rule")
    args = parser.parse_args()
    scan(args.video, json.loads(args.cache.read_text(encoding="utf-8")), args.side, args.output,
         shoe_model=args.shoe_model)
