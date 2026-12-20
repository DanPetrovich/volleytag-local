#!/usr/bin/env python3
"""Compare review hints with logged events and (separately) verified visible contacts."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median
from urllib.parse import urlencode

from review_coverage import join_hints

QUEUE = "volleytag.exact-contact-queue"
DECISIONS = {"contact", "nongame_contact", "no_contact", "offscreen_contact", "uncertain"}


def matches(truth, proposed, tolerance):
    """Maximum number of one-to-one pairs on a line at a fixed tolerance."""
    peaks = sorted(proposed)
    i = hits = 0
    for mark in sorted(truth):
        while i < len(peaks) and peaks[i] < mark - tolerance:
            i += 1
        if i < len(peaks) and peaks[i] <= mark + tolerance:
            hits += 1
            i += 1
    return hits


def uniform_control(grid, count):
    return [grid[int((i + .5) * len(grid) / count)] for i in range(count)]


def propose(samples, windows, duration, *, max_peaks=None):
    """Keep up to five peaks per minute and an equally sized uniform control."""
    grid = sorted(t for t in samples if any(w["start_s"] <= t <= w["end_s"] for w in windows))
    limit = int(duration // 12)
    if not grid or not limit:
        raise ValueError("need review windows and at least 12 seconds")
    if max_peaks is not None:
        if max_peaks <= 0:
            raise ValueError("need a positive comparison budget")
        limit = min(limit, max_peaks)
    peaks = []
    for t in sorted(grid, key=lambda x: -samples[x]):
        if samples[t] > 0 and all(abs(t - prev) >= 3 for prev in peaks):
            peaks.append(t)
            if len(peaks) == limit:
                break
    return dict(ball=sorted(peaks), uniform=uniform_control(grid, len(peaks)))


def from_cache(path, playback):
    import numpy as np

    hints = join_hints([playback])
    with np.load(path, allow_pickle=False) as data:
        video = str(data["video"].item())
        start, end = float(data["start_s"]), float(data["end_s"])
        times, features = data["times"], data["features"]
    if (video != hints["video"] or not hints["start_s"] <= start < end <= hints["end_s"]
            or times.ndim != 1 or not len(times) or features.shape != (len(times), 89)
            or not np.isfinite(features).all() or not np.isfinite(times).all()):
        raise ValueError("incompatible review features or playback file")
    # Mirror extract_review_features.review_times without requiring OpenCV to read a cache.
    if (len(times) != math.floor(end - start - 5 + 1e-6) + 1
            or not np.array_equal(times, start + 3 + np.arange(len(times)))):
        raise ValueError("incomplete or shifted review time grid")
    samples = {}
    # extract_review_features stores 38 motion features, then 5 detection counts,
    # then 5 (confidence, x, y, area) tuples from trajectory_features.
    for t, row in zip(times, features, strict=True):
        for dt, confidence in zip((-1, -.5, 0, .5, 1), row[43:63:4], strict=True):
            tick = float(t + dt)
            if not 0 <= confidence <= 1 or samples.setdefault(tick, float(confidence)) != confidence:
                raise ValueError("conflicting or invalid ball observations")
    return dict(video=video, start_s=start, end_s=end,
                proposals=propose(samples, hints["windows"], end - start))


def review_items(source, clip, backup, fps, manual_delay_s=None):
    if (backup.get("player") != 51 or not math.isfinite(fps) or fps <= 0
            or backup.get("frozen_tests_used")):
        raise ValueError("expected a development backup for player 51 and valid fps")
    items = []
    if manual_delay_s is not None and not 0 < manual_delay_s < 7:
        raise ValueError("manual delay must be inside the seven-second lead-in")
    left, right = clip["start_s"], clip["end_s"]
    for row in backup["events"]:
        if int(row["set"]) != 1 or row.get("player", 51) != 51:
            continue
        t = float(row["timestamp"])
        if not math.isfinite(t) or t < 0:
            raise ValueError("invalid event timestamp")
        if left <= t < right:
            item = dict(id=f"timing-{source}-{row['id']}", source=source,
                        event_id=row["id"], video=clip["video"], action=row["action"],
                        input_source=row.get("source"), fps=fps, approx_time_s=t,
                        window_start_s=max(left, t - 7), window_end_s=min(right, t + 1))
            # Voice timestamps may already include the user's configured offset.
            if item["input_source"] == "manual" and manual_delay_s is not None:
                cue = round(t - manual_delay_s, 3)
                if item["window_start_s"] < cue < item["window_end_s"]:
                    item["review_cue_s"] = cue
            items.append(item)
    if len({r["id"] for r in items}) != len(items):
        raise ValueError("duplicate event ID")
    return sorted(items, key=lambda item: item["approx_time_s"])


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_answers(queue_path, answer_path):
    payload = read_json(answer_path)
    if (payload.get("kind") != "volleytag.exact-contact-results"
            or not isinstance(payload.get("answers"), dict)
            or Path(payload["queue"]).resolve() != queue_path.resolve()):
        raise ValueError("answers belong to a different queue")
    return payload["answers"]


def build(groups, manual_delay_s=None):
    import cv2

    items, clips = [], []
    for source, (cache, windows, events) in enumerate(groups):
        clip = from_cache(cache, read_json(windows))
        video = Path(clip["video"])
        if (video.is_absolute() or Path("vision/runs").resolve() not in video.resolve().parents
                or any(c["video"] == clip["video"] for c in clips)):
            raise ValueError("use distinct local development recordings under vision/runs/")
        cap = cv2.VideoCapture(str(video))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT) < clip["end_s"] * fps - 1:
                raise ValueError("missing or too short video")
        finally:
            cap.release()
        items.extend(review_items(source, clip, read_json(events), fps, manual_delay_s))
        clips.append(clip)
    if not items:
        raise ValueError("no first-set marks in selected intervals")
    return dict(schema_version=1, kind=QUEUE, clips=clips, items=items)


def compare(times, proposals, logged):
    result = {"total": len(times), "budget_used": len(proposals["ball"])}
    for name, peaks in proposals.items():
        for lag in ((0, 2) if logged else (0,)):
            predictions = [t + lag for t in peaks]
            result[f"{name}_plus_{lag}s"] = {
                f"within_{tol}s": matches(times, predictions, tol) for tol in (.25, .5, 1, 2)}
    return result


def cue_errors(errors):
    """Keep the original event pairing even when consecutive contact windows overlap."""
    absolute = [abs(round(float(e), 3)) for e in errors]
    return dict(total=len(absolute),
                median_abs_error_s=round(median(absolute), 4) if absolute else None,
                within_250ms=sum(e <= .25 for e in absolute),
                within_500ms=sum(e <= .5 for e in absolute),
                within_1s=sum(e <= 1 for e in absolute))


def report(queue, answers=None):
    if queue.get("kind") != QUEUE or not queue.get("clips"):
        raise ValueError("expected contact timing queue")
    items = queue["items"]
    expected = {r["id"] for r in items}
    if len(expected) != len(items) or (answers is not None and set(answers) != expected):
        raise ValueError("need one answer per queue item")
    for row in items:
        if (row["source"] not in range(len(queue["clips"]))
                or queue["clips"][row["source"]]["video"] != row["video"]):
            raise ValueError("queue item assigned to wrong recording")
    result = []
    for index, clip in enumerate(queue["clips"]):
        rows = [r for r in items if r["source"] == index]
        # A visual check has no logged event. Never use its clip position as a timestamp.
        marks = [r["approx_time_s"] for r in rows if r.get("input_source") != "visual_check"]
        entry = {"source": index, "logged": compare(marks, clip["proposals"], True)}
        if answers is not None:
            exact, lags, counts, errors = [], [], Counter(), []
            checks, extra = Counter(), []
            for item in rows:
                answer = answers[item["id"]]
                decision = answer["decision"]
                if answer.get("item_id") != item["id"] or decision not in DECISIONS:
                    raise ValueError("answer does not match queue")
                t = answer.get("exact_contact_time_s")
                if decision in {"contact", "nongame_contact"} and (
                        t is None or not item["window_start_s"] <= t <= item["window_end_s"]):
                    raise ValueError("contact outside the reviewed interval")
                if item.get("input_source") == "visual_check":
                    checks[decision] += 1
                    if decision == "contact":
                        extra.append(t)
                    continue
                counts[decision] += 1
                if decision == "contact":
                    exact.append(t)
                    lags.append(item["approx_time_s"] - t)
                    if item.get("input_source") == "manual" and "review_cue_s" in item:
                        errors.append(item["review_cue_s"] - t)
            entry.update(decisions=dict(counts), visible=compare(exact, clip["proposals"], False),
                         median_log_delay_s=round(median(lags), 3) if lags else None)
            if checks:
                entry["visual_checks"] = dict(decisions=dict(checks), visible=compare(
                    extra, clip["proposals"], False))
            if any("review_cue_s" in item for item in rows):
                entry["manual_review_cue"] = cue_errors(errors)
        result.append(entry)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("queue", help="use first set development clips only")
    create.add_argument("--clip", type=Path, nargs=3, action="append", required=True,
                        metavar=("REVIEW_NPZ", "PLAYBACK_JSON", "EVENT_BACKUP"))
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--manual-delay-s", type=float,
                        help="optional review cue before manual log times, no effect on predictions")
    score = sub.add_parser("report")
    score.add_argument("queue", type=Path)
    score.add_argument("--answers", type=Path)
    args = parser.parse_args()
    answers = None
    if args.command == "queue":
        path = args.output.resolve()
        if path.suffix != ".json" or Path("vision/runs").resolve() not in path.parents:
            parser.error("choose a new JSON path in vision/runs/")
        if path.exists() or path.with_name(path.stem + "-answers.json").exists():
            parser.error("queue or answers already exist")
        queue = build(args.clip, args.manual_delay_s)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            json.dump(queue, handle, indent=2, allow_nan=False, ensure_ascii=False)
        print("web/exact-contact-review.html?" + urlencode({"queue": path.relative_to(Path.cwd())}))
    else:
        queue = read_json(args.queue)
        if args.answers:
            answers = read_answers(args.queue, args.answers)
    print(json.dumps(report(queue, answers), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
