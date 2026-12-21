#!/usr/bin/env python3
"""Build a private #51 rally shortlist, or a separate blind whole-rally audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

from review_coverage import join_hints, reviewed_intervals

KIND = "volleytag.personal-rallies"
YES, NO = "player51_touch", "no_player51_touch"
DECISIONS = (YES, NO, "uncertain", "bad_window")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def local(path, suffix=None):
    target = path.resolve()
    if Path("vision/runs").resolve() not in target.parents or (suffix and target.suffix != suffix):
        raise ValueError("use a private project file under vision/runs/")
    return target.relative_to(Path.cwd()).as_posix()


def check_video(video):
    path = Path(video)
    if (local(path) != video or not path.is_file() or any(c in video for c in r"\%?#")
            or any(part.lower() == "set3" or part.lower().startswith(("set3.", "set3-", "set3_"))
                   for part in path.parts)):
        raise ValueError("expected an existing local development video")


def windows(candidates, start, end, margin=2.):
    """Retain one card per proposal. Share overlapping context, never fuse points."""
    if not 0 <= start < end or not math.isfinite(end) or not 0 <= margin < math.inf:
        raise ValueError("invalid review range")
    spans = [(r["start_s"], r["end_s"]) for r in candidates]
    for i, (left, right) in enumerate(spans):
        if not start <= left < right <= end or (i and (
                left <= spans[i - 1][0] or right <= spans[i - 1][1])):
            raise ValueError("unordered, nested or out-of-clip proposal")
    output = []
    for i, (left, right) in enumerate(spans):
        lo = (spans[i - 1][1] + left) / 2 if i else start
        hi = (right + spans[i + 1][0]) / 2 if i + 1 < len(spans) else end
        output.append((max(lo, left - margin), min(hi, right + margin)))
    return output


def item(video, left, right, **metadata):
    identity = json.dumps([video, float(left), float(right)]).encode()
    return dict(id="r-" + hashlib.sha256(identity).hexdigest()[:20], video=video,
                window_start_s=left, window_end_s=right, selected=False, **metadata)


def audit(timelines):
    """Include all manually checked points, even when the detector missed them."""
    result = []
    for path, answers in timelines:
        q = read(path)
        check_video(q["video"])
        reviewed_intervals(dict(q, windows=[]), path, answers)
        results = read(answers)
        if any(str(source.get("set")) == "3" for source in (q, results)):
            raise ValueError("development clips only")
        rows = [r for r in results["rallies"] if not r.get("clipped")]
        for row, (left, right) in zip(rows, windows(rows, q["start_s"], q["end_s"], 1.)):
            result.append(item(q["video"], left, right, rally_id=row["id"],
                               start_s=row["start_s"], end_s=row["end_s"]))
    return manifest(result, "audit")


def manifest(items, mode):
    if not items or mode not in ("experiment", "audit"):
        raise ValueError("expected a nonempty rally queue and a known mode")
    previous = {}
    for row in items:
        video = row["video"]
        if (type(row["selected"]) is not bool or not
                previous.get(video, 0) <= row["window_start_s"] < row["window_end_s"] < math.inf):
            raise ValueError("overlapping or unordered cards")
        previous[video] = row["window_end_s"]
    return dict(schema_version=1, kind=KIND, mode=mode, player=51, frozen_tests_used=False, items=items)


def observations(ball_path, hints, player_path, model=None):
    """Align the top ball and player boxes on the original half-second grid."""
    import numpy as np
    from contact_uncertainty import detect, grid

    local(ball_path, ".npz")
    local(player_path, ".npz")
    video, start, end = (hints[k] for k in ("video", "start_s", "end_s"))
    check_video(video)
    with np.load(ball_path, allow_pickle=False) as data:
        if (str(data["video"].item()) != video or float(data["start_s"]) != start
                or float(data["end_s"]) != end):
            raise ValueError("ball cache and hint clip do not match")
        ts, features = data["times"], data["features"]
    if (ts.ndim != 1 or not len(ts) or not np.array_equal(ts, np.arange(start + 3, end - 1))
            or features.shape != (len(ts), 89) or not np.isfinite(features).all()):
        raise ValueError("invalid ball cache grid")
    balls = {}
    for t, row in zip(ts, features):
        for j, (confidence, x, y, _) in enumerate(row[43:63].reshape(5, 4)):
            key = float(t) + j / 2 - 1
            box = (float(confidence), float(x), float(y))
            if min(box) < 0 or max(box) > 1 or balls.setdefault(key, box) != box:
                raise ValueError("conflicting or invalid ball observations")
    times = grid(hints, hints)
    if not len(times):
        raise ValueError("no player samples in this clip")
    if model is not None:
        with model.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if player_path.exists():
        with np.load(player_path, allow_pickle=False) as cache:
            if (str(cache["video"].item()) != video or not np.array_equal(times, cache["ts"])
                    or (model is not None and ("model_sha256" not in cache
                                               or str(cache["model_sha256"].item()) != digest))):
                raise ValueError("stale player cache")
            players = cache["players"]
            detector = str(cache["model"].item())
    else:
        if model is None:
            raise ValueError("missing player cache, pass a local #51 detector via --model")
        players = detect(video, start, times, model)
        detector = model.name
        player_path.parent.mkdir(exist_ok=True, parents=True)
        with player_path.open("xb") as handle:
            np.savez_compressed(handle, video=video, ts=times, players=players,
                                model=detector, model_sha256=digest)
    if (players.shape != (len(times), 5) or not np.isfinite(players).all()
            or np.min(players) < 0 or np.max(players) > 1):
        raise ValueError("invalid player boxes")
    return detector, {float(t): (boxes, balls[t]) for t, boxes in zip(times, players)}


def priority(samples, duration):
    """Exploratory ranking only. This score is not a probability of a touch."""
    import numpy as np
    from contact_uncertainty import dip_scores

    if not samples:
        return 0.
    times = sorted(samples)
    players = np.array([samples[t][0] for t in times])
    loss = dip_scores(np.array(times), players)
    proximity = instability = 0.
    for t, (confidence, x, y, width, height), dip in zip(times, players, loss):
        for at in (t - .5, t, t + .5):
            if at not in samples:
                continue
            ball, bx, by = samples[at][1]
            weight = 1. if at == t else .75
            # A contact can be above the head or to either side of the torso.
            dx = (bx - x) / max(width, .4 * height, .015)
            dy = (by - y + .3 * height) / max(.6 * height, .02)
            distance_weight = math.exp(-.5 * (dx * dx + dy * dy))
            proximity = max(proximity, weight * math.sqrt(confidence * ball) * distance_weight)
            instability = max(instability, weight * dip * math.sqrt(ball))
    return float(.5 * proximity + .25 * instability + .25 * min(1., duration / 15))


def predict(clips, model=None):
    """Rank adjacent chunks of a single video together. No journal or labels as input."""
    hints = [read(paths[0]) for paths in clips]
    if any(h.get("frozen_tests_used") or h.get("split") not in (None, "train", "calibration")
           or str(h.get("set")) == "3" for h in hints):
        raise ValueError("development clips only")
    joined = join_hints(hints)
    spans = windows(joined["candidates"], joined["start_s"], joined["end_s"])
    samples, detectors = {}, set()
    for hint, (_, ball_path, player_path) in zip(hints, clips):
        windows(hint["candidates"], hint["start_s"], hint["end_s"])
        detector, points = observations(ball_path, hint, player_path, model)
        detectors.add(detector)
        samples.update(points)
    if len(detectors) != 1:
        raise ValueError("expected one player detector per match")
    items, scores = [], []
    for left, right in spans:
        rows = {t: v for t, v in samples.items() if left <= t < right}
        scores.append(priority(rows, right - left))
        items.append(item(joined["video"], left, right))
    budget = math.ceil(2 * len(scores) / 3)
    for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:budget]:
        items[i]["selected"] = True
    return manifest(items, "experiment")


def summary(items):
    return dict(cards=len(items), seconds=round(sum(x["window_end_s"] - x["window_start_s"] for x in items), 3))


def coverage(cards, reference, answers):
    """Only credit an intact rally in a card that does not overlap another rally."""
    hits = Counter()
    empty = mixed = partial = 0
    for card in cards:
        left, right = card["window_start_s"], card["window_end_s"]
        rows = [r for r in reference if r["video"] == card["video"]
                and left < r["end_s"] and r["start_s"] < right]
        if not rows:
            empty += 1
        elif len(rows) > 1:
            mixed += 1
        elif left <= rows[0]["start_s"] and rows[0]["end_s"] <= right:
            hits[answers[rows[0]["id"]]["decision"]] += 1
        else:
            partial += 1
    return dict(**summary(cards), empty=empty, mixed=mixed, partial=partial,
                whole=sum(hits.values()), whole_by_answer=dict(hits))


def compare(reference, answers, forecasts):
    """Compare equal numbers of cards per recording, counting segmentation misses."""
    cards, selected, longest = [], [], []
    videos = set()
    for path in forecasts:
        q = read(path)
        if (q.get("kind") != KIND or q.get("mode") != "experiment" or q.get("schema_version") != 1
                or q.get("player") != 51 or q.get("frozen_tests_used") is not False):
            raise ValueError("expected a development forecast")
        rows = manifest(q["items"], q["mode"])["items"]
        video = rows[0]["video"]
        if video in videos or any(r["video"] != video for r in rows):
            raise ValueError("use one forecast per video")
        videos.add(video)
        cards.extend(rows)
        kept = [r for r in rows if r["selected"]]
        selected.extend(kept)
        longest.extend(sorted(rows, key=lambda x: x["window_start_s"] - x["window_end_s"])[:len(kept)])
    if videos != {r["video"] for r in reference} or any(
            not r["window_start_s"] <= r["start_s"] < r["end_s"] <= r["window_end_s"]
            for r in reference):
        raise ValueError("expected the same videos and valid reviewed boundaries")
    return {name: coverage(rows, reference, answers)
            for name, rows in (("all", cards), ("personal", selected), ("longest", longest))}


def report(queue_path, forecasts=()):
    queue = read(queue_path)
    path = queue_path.with_name(queue_path.stem + "-answers.json")
    result = read(path)
    if (queue.get("kind") != KIND or queue.get("frozen_tests_used") is not False
            or queue.get("schema_version") != 1 or result.get("schema_version") != 1
            or queue.get("player") != 51 or result.get("kind") != KIND + "-results"
            or result["queue"] != local(queue_path, ".json")):
        raise ValueError("wrong queue or results")
    items, answers = queue["items"], result["answers"]
    manifest(items, queue["mode"])
    by_id = {row["id"]: row for row in items}
    if len(by_id) != len(items) or any(
            key not in by_id or value["item_id"] != key or value["decision"] not in DECISIONS
            for key, value in answers.items()):
        raise ValueError("invalid answers")
    counts = Counter(a["decision"] for a in answers.values())
    stats = dict(**summary(items), pending=len(items) - len(answers), answers=dict(counts))
    if forecasts:
        if queue["mode"] != "audit" or stats["pending"]:
            raise ValueError("comparison requires a completed blind audit")
        stats["comparison"] = compare(items, answers, forecasts)
    if queue["mode"] == "experiment":
        selected = [x for x in items if x["selected"]]
        kept = Counter(answers[x["id"]]["decision"] for x in selected if x["id"] in answers)
        stats["shortlist"] = dict(**summary(selected), answers=dict(kept))
        if not stats["pending"]:
            # Card-level only: no estimate for points the segmenter skipped.
            stats["confirmed_cards_retained"] = kept[YES] / counts[YES] if counts[YES] else None
            known = kept[YES] + kept[NO]
            stats["share_touch_among_definite_selected"] = kept[YES] / known if known else None
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("predict", "audit"):
        cmd = modes.add_parser(name)
        cmd.add_argument("--output", type=Path, required=True)
        if name == "predict":
            cmd.add_argument("--clip", type=Path, action="append", required=True, nargs=3,
                             metavar=("HINTS", "BALL_NPZ", "PLAYER_NPZ"))
            cmd.add_argument("--model", type=Path)
        else:
            cmd.add_argument("--timeline", type=Path, action="append", required=True,
                             nargs=2, metavar=("QUEUE", "AUDITED_RESULTS"))
    stats = modes.add_parser("report")
    stats.add_argument("queue", type=Path)
    stats.add_argument("--compare", type=Path, action="append", default=[], metavar="FORECAST")
    args = parser.parse_args()
    if args.mode == "report":
        print(json.dumps(report(args.queue, args.compare), indent=2))
        return
    path = local(args.output, ".json")
    if args.output.exists() or args.output.with_name(args.output.stem + "-answers.json").exists():
        parser.error("choose a new path without existing answers")
    queue = predict(args.clip, args.model) if args.mode == "predict" else audit(args.timeline)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(queue, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(summary(queue["items"]))
    if args.mode == "predict":
        print("Shortlist", summary([x for x in queue["items"] if x["selected"]]))
    print("web/personal-rallies.html?" + urlencode(dict(queue=path)))


if __name__ == "__main__":
    main()
