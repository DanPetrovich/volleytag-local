#!/usr/bin/env python3
"""Join adjacent prediction clips and optionally measure time spent near manual marks."""

import argparse
import json
import math
from pathlib import Path
from urllib.parse import urlencode


def join_hints(clips: list[dict]) -> dict:
    if not clips:
        raise ValueError("no clips")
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
            if windows and windows[-1]["end_s"] == left:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="+", type=Path)
    parser.add_argument("--events", type=Path, help="matching manual JSON backup, aggregate check only")
    parser.add_argument("--output", type=Path, help="new hints file for playback")
    args = parser.parse_args()
    if not args.output and not args.events:
        parser.error("specify --events or --output")
    data = join_hints([json.loads(path.read_text()) for path in args.clips])
    if args.events:
        print(json.dumps(coverage(data, json.loads(args.events.read_text())["events"])))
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
