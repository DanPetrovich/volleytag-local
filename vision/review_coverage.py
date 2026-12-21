#!/usr/bin/env python3
"""Join adjacent prediction clips and optionally measure time spent near manual marks."""

import argparse
import json
import math
from pathlib import Path
from urllib.parse import urlencode

from build_dense_rally_state_samples import validate_rallies


def join_hints(clips: list[dict], min_pause_s: float = 0.) -> dict:
    if not clips:
        raise ValueError("no clips")
    if not math.isfinite(min_pause_s) or min_pause_s < 0:
        raise ValueError("minimum pause must be finite and non-negative")
    first = clips[0]
    start = end = float(first["start_s"])
    windows, candidates = [], []
    for clip in clips:
        if (clip["kind"] != "volleytag.rally-assist.v1" or clip["video"] != first["video"]
                or clip["start_s"] != end or not 0 <= end < clip["end_s"]
                or not math.isfinite(clip["end_s"])):
            raise ValueError("expected adjacent clips of one local video in chronological order")
        end = clip["end_s"]
        previous_end = clip["start_s"]
        for row in clip["windows"]:
            left, right = row["start_s"], row["end_s"]
            if not previous_end <= left < right <= end:
                raise ValueError("invalid or overlapping review windows")
            previous_end = right
            # Only bridge internal playback gaps. Keep raw proposals and clip edges intact.
            if windows and (windows[-1]["end_s"] == left or left - windows[-1]["end_s"] < min_pause_s):
                windows[-1]["end_s"] = right
            else:
                windows.append(dict(start_s=left, end_s=right))
        candidates.extend(clip["candidates"])
    return dict(kind=first["kind"], video=first["video"], start_s=start, end_s=end,
                windows=windows, candidates=candidates)


def coverage(data: dict, events: list[dict]) -> dict:
    start, end = data["start_s"], data["end_s"]
    duration = end - start
    windows = data["windows"]
    timestamps = [e["timestamp"] for e in events if start <= e["timestamp"] < end]
    normal = sum(w["end_s"] - w["start_s"] for w in windows) if windows else duration
    hits = sum(not windows or any(w["start_s"] <= t < w["end_s"] for w in windows)
               for t in timestamps)
    return dict(marks=len(timestamps), hits=hits,
                mark_coverage=hits / len(timestamps) if timestamps else None,
                duration_s=duration, normal_s=normal, normal_fraction=normal / duration,
                playback_estimate_s=normal + (duration - normal) / 2.5)


def live_coverage(data: dict, rallies: list[dict]) -> dict:
    """Measure playback speed during play, independently of any player's event log."""
    validate_rallies(rallies, data["start_s"], data["end_s"])
    windows = data["windows"] or [data]  # The player disables acceleration with no hints.
    live = normal = 0.
    full = missed = short = short_full = clipped = 0
    accelerated = {part: dict(rallies=0, seconds=0.) for part in ("whole", "start", "inside", "end")}
    for row in rallies:
        start, end = float(row["start_s"]), float(row["end_s"])
        if not math.isfinite(start + end):
            raise ValueError("invalid rally time")
        if row.get("clipped"):
            clipped += 1
            continue
        duration = end - start
        spans = [(max(start, w["start_s"]), min(end, w["end_s"])) for w in windows
                 if w["start_s"] < end and w["end_s"] > start]
        overlap = sum(right - left for left, right in spans)
        covered = math.isclose(overlap, duration, abs_tol=1e-6)
        # Parts partition time. A rally can lose both edges and several internal gaps.
        if not covered:
            if spans:
                losses = dict(start=spans[0][0] - start, end=end - spans[-1][1],
                              inside=sum(b[0] - a[1] for a, b in zip(spans, spans[1:])))
            else:
                losses = dict(whole=duration)
            for part, seconds in losses.items():
                if seconds > 0:
                    accelerated[part]["rallies"] += 1
                    accelerated[part]["seconds"] += seconds
        live += duration
        normal += overlap
        full += covered
        missed += overlap == 0
        if duration < 4:
            short += 1
            short_full += covered
    for stats in accelerated.values():
        stats["seconds"] = round(stats["seconds"], 3)
    return dict(rallies=len(rallies) - clipped, clipped_excluded=clipped, full=full,
                accelerated_s=round(live - normal, 3), accelerated_by_part=accelerated,
                fully_accelerated=missed, short=short, short_full=short_full,
                live_s=round(live, 3), live_normal_s=round(normal, 3),
                live_normal_fraction=normal / live if live else None)


def reviewed_intervals(data, queue_path, results_path):
    queue, results = (json.loads(path.read_text()) for path in (queue_path, results_path))
    if (queue.get("kind") != "volleytag.rally-interval-timeline-review-queue"
            or results.get("kind") != "volleytag.rally-interval-timeline-results"
            or any(queue.get(k) != data[k] for k in ("video", "start_s", "end_s"))
            or results.get("video", data["video"]) != data["video"]
            or not results.get("queue") or Path(results["queue"]).resolve() != queue_path.resolve()
            or queue.get("split") not in {"train", "calibration"}
            or results.get("split") != queue["split"]
            or any(r.get("frozen_tests_used") is not False for r in (queue, results))
            or results.get("pending_start") is not None):
        raise ValueError("expected a matching completed development timeline")
    rows = results["rallies"]
    answers = results.get("audit_answers", {})
    if (len({r["id"] for r in rows}) != len(rows)
            or any(answers.get(r["id"], {}).get("decision") not in {"correct", "adjusted", "added"}
                   for r in rows)):
        raise ValueError("duplicate or unreviewed rally")
    return live_coverage(data, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="+", type=Path)
    parser.add_argument("--events", type=Path, help="matching manual JSON backup, aggregate check only")
    parser.add_argument("--timeline", type=Path, nargs=2, metavar=("QUEUE", "RESULTS"),
                        help="compare playback windows with a reviewed development timeline")
    parser.add_argument("--min-pause-s", type=float, default=0.,
                        help="leave shorter internal gaps at normal speed (original seconds)")
    parser.add_argument("--output", type=Path, help="new hints file for playback")
    args = parser.parse_args()
    if not args.output and not args.events and not args.timeline:
        parser.error("specify --events, --timeline or --output")
    data = join_hints([json.loads(path.read_text()) for path in args.clips], args.min_pause_s)
    if args.events:
        print(json.dumps(coverage(data, json.loads(args.events.read_text())["events"])))
    if args.timeline:
        print(json.dumps(reviewed_intervals(data, *args.timeline), allow_nan=False))
    if args.output:
        output = args.output.resolve()
        if Path("vision/runs").resolve() not in output.parents or output.suffix != ".json":
            parser.error("save a new private JSON under vision/runs/")
        with output.open("x", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write("\n")
        path = output.relative_to(Path.cwd()).as_posix()
        print("web/index.html?" + urlencode(dict(match="assist-" + path, assist="/" + path)))


if __name__ == "__main__":
    main()
