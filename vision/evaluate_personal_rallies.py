#!/usr/bin/env python3
"""Reproduce the whole-rally development comparison without changing the player."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import personal_rallies as pr
from contact_uncertainty import detect
from rally_assist import ROOT, TRAINING, aligned, assess, development, review_windows


def ball_grid(spec, source):
    """Unpack the original dense observations. Only the time grid is used, never cache labels."""
    idx, _, _, prefix = spec
    raw = pr.read(ROOT / f"{prefix}dense-state-1s-queue.json")
    start, end = source["start_s"], source["end_s"]
    times = range(int(start) + 3, int(end) - 1)
    ids = [f"dense-rally-s{idx}-t{t:.3f}" for t in times]
    if (start != int(start) or raw.get("frozen_tests_used") is not False
            or raw["source"] != idx or raw["video"] != source["video"]
            or (raw["start_s"], raw["end_s"]) != (start, end)
            or not {row["id"] for row in raw["items"]}.issubset(ids)):
        raise ValueError("wrong development source")
    rows = aligned(ROOT / f"{prefix}dense-state-1s-ball.npz", idx, ids, 51)
    balls = {}
    for t, row in zip(times, rows, strict=True):
        for i, box in enumerate(row[5:25].reshape(5, 4)):
            # The old extractor processed duplicate frames in different batches.
            previous = balls.setdefault(t - 1 + i / 2, box[:3])
            if not np.allclose(previous, box[:3], atol=1e-5, rtol=0):
                raise ValueError("contradictory ball detections")
    return balls


def samples(spec, source, proposals, cache, model):
    video = source["video"]
    pr.check_video(video)
    pr.local(cache, ".npz")
    start, end = source["start_s"], source["end_s"]
    spans = review_windows(proposals, start, end)
    balls = ball_grid(spec, source)
    # A fractional clip tail may lack a final half-second sample. Do not invent it.
    ts = np.array([t for t in sorted(balls) if any(w["start_s"] <= t <= w["end_s"] for w in spans)])
    if not len(ts):
        raise ValueError("no aligned frames")
    positions = np.stack([balls[t] for t in ts])
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if (data["video"].item() != video or data["model_sha256"].item() != digest
                    or not np.array_equal(data["ts"], ts) or not np.array_equal(data["balls"], positions)):
                raise ValueError("stale development cache")
            players = data["players"]
    else:
        players = detect(video, start, ts, model)
    if (players.shape != (len(ts), 5) or any(
            not np.isfinite(m).all() or m.min() < 0 or m.max() > 1 for m in (players, positions))):
        raise ValueError("invalid observations")
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("xb") as handle:
            np.savez_compressed(handle, ts=ts, video=video, balls=positions, players=players,
                                model=model.name, model_sha256=digest)
    return {float(t): (p, b) for t, p, b in zip(ts, players, positions, strict=True)}


def reach(points, duration):
    """Fixed 16:9 hypothesis, allowing for the ball above a jumping player."""
    peaks, overhead, moving, activity, weights = [], [], [], [], []
    for t, (player, ball) in points.items():
        confidence, x, y, _, h = player
        if not confidence or h < .01:
            continue
        neighbors = [points[u] for u in (t - .5, t + .5) if u in points]
        shifts = [math.hypot((p[1] - x) * 16 / 9, p[2] - y) / h for p, _ in neighbors if p[0] > .3]
        motion = min(1., min(shifts)) if shifts else 0.
        activity.append(motion * confidence)
        prob, bx, by = ball
        if prob < .12:
            continue
        stationary = sum(b[0] > .10 and math.hypot(b[1] - bx, b[2] - by) < .01 for _, b in neighbors)
        dx, dy = abs(bx - x) * 16 / 9 / h, (y - by) / h
        weight = math.sqrt(confidence * prob) * .35 ** stationary
        horizontal = math.exp(-.5 * (dx / .50) ** 2)
        quality = weight * horizontal * math.exp(-.5 * (max(0., -.12 - dy, dy - 1.) / .35) ** 2)
        peaks.append(quality)
        overhead.append(quality if dy >= .5 else 0.)
        moving.append(quality * motion)
        weights.append(weight)
    top = sorted(peaks, reverse=True)[:2]
    score = 1 - math.prod(1 - value for value in top)
    features = [math.log(max(1., duration)), max(peaks, default=0.), sum(top) / 2,
                max(overhead, default=0.), max(moving, default=0.),
                sum(sorted(activity, reverse=True)[:2]) / 2, sum(weights) / max(1, len(points))]
    return .8 * score + .2 * min(1., duration / 15), features


def describe(video, spans, points):
    rows = []
    for start, end in spans:
        block = {t: v for t, v in points.items() if start <= t < end}
        score, vector = reach(block, end - start)
        rows.append(dict(card=pr.item(video, start, end), features=vector, reach=score,
                         personal=pr.priority(block, end - start), longest=end - start))
    return rows


def fit(rows, reference, answers):
    """Train only on isolated, fully covered rallies with a definite human answer."""
    x, y = [], []
    for row in rows:
        hits = pr.coverage([row["card"]], reference, answers)["whole_by_answer"]
        if hits.get(pr.YES) or hits.get(pr.NO):
            x.append(row["features"])
            y.append(bool(hits.get(pr.YES)))
    if len(set(y)) != 2:
        raise ValueError("both classes are required for fitting")
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=.1, class_weight="balanced", max_iter=500)).fit(x, y)


def rank(groups, reference, answers):
    """Hold out the whole recording, including when standardizing features."""
    videos = [group[0]["card"]["video"] for group in groups]
    if len(set(videos)) != len(groups) or any(
            r["card"]["video"] != v for v, group in zip(videos, groups) for r in group):
        raise ValueError("expected separate recordings")
    for held in groups:
        model = fit([r for group in groups if group is not held for r in group], reference, answers)
        for r, value in zip(held, model.predict_proba([r["features"] for r in held])[:, 1], strict=True):
            r["logistic"] = float(value)


def measure(groups, reference, answers, fraction):
    result = {}
    for name in ("all", "longest", "personal", "reach", "logistic"):
        selected = []
        for group in groups:
            budget = math.ceil(fraction * len(group))
            selected.extend(group if name == "all" else sorted(group, key=lambda r: -r[name])[:budget])
        result[name] = pr.coverage([r["card"] for r in selected], reference, answers)
    return result


def external_clip(paths, model, groups, reference, answers):
    """Evaluate only. The new recording never enters development or training."""
    audit_path, hints_path, ball_path, player_path = paths
    hints = pr.read(hints_path)
    audit = pr.read(audit_path)
    video = hints["video"]
    start, end = hints["start_s"], hints["end_s"]
    if (video in {r["video"] for r in reference} or hints.get("frozen_tests_used")
            or hints.get("split") not in (None, "train", "calibration") or str(hints.get("set")) == "3"
            or audit["mode"] != "audit" or pr.report(audit_path)["pending"]
            or (audit.get("start_s", start), audit.get("end_s", end)) != (start, end)
            or any(r["video"] != video or not start <= r["start_s"] < r["end_s"] <= end
                   for r in audit["items"])):
        raise ValueError("use a new non-frozen recording with a completed audit on this interval")
    if not player_path.is_file():
        raise ValueError("generate a player cache with predict first")
    _, points = pr.observations(ball_path, hints, player_path, model)
    spans = pr.windows(hints["candidates"], start, end)
    rows = describe(video, spans, points)
    if rows:
        classifier = fit([r for group in groups for r in group], reference, answers)
        scores = classifier.predict_proba([r["features"] for r in rows])[:, 1]
        for r, value in zip(rows, scores, strict=True):
            r["logistic"] = float(value)
    labels = pr.read(audit_path.with_name(audit_path.stem + "-answers.json"))["answers"]
    return [rows], audit["items"], labels


def evaluate(queue, cache_dir, model, probe=None):
    timelines = [(ROOT / f"source-{name}-{span}-queue.json", ROOT / f"source-{name}-{span}-audit-results.json")
                 for _, name, span, _ in TRAINING]
    expected = pr.audit(timelines)
    if pr.read(queue) != expected or pr.report(queue)["pending"]:
        raise ValueError("expected the completed blind review of the three development clips")
    sources = [development(ROOT, spec) for spec in TRAINING]
    groups = []
    for spec, held in zip(TRAINING, sources, strict=True):
        proposals = assess([s for s in sources if s is not held], held)["predictions"]
        spans = pr.windows(proposals, held["start_s"], held["end_s"])
        points = samples(spec, held, proposals, cache_dir / (held["name"] + ".npz"), model)
        groups.append(describe(held["video"], spans, points))
    answers = pr.read(queue.with_name(queue.stem + "-answers.json"))["answers"]
    reference = expected["items"]
    if probe:
        groups, reference, answers = external_clip(probe, model, groups, reference, answers)
    else:
        rank(groups, reference, answers)
    result = {key: measure(groups, reference, answers, fraction)
              for key, fraction in (("two_thirds", 2/3), ("half", .5))}
    result["reference"] = pr.report(probe[0] if probe else queue)["answers"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--probe", nargs=4, type=Path, metavar=("AUDIT", "HINTS", "BALL_NPZ", "PLAYER_NPZ"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.queue, args.cache_dir, args.model, args.probe), indent=2, allow_nan=False))
