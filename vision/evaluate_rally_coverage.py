"""Remove each rally in turn from a single segment. Measure flight search without score hints."""

import argparse
import json
from math import isfinite
from pathlib import Path

from court_play import airborne
from night_referee import exclusions
from paired_review import digest
from rally_coverage import extended_proposals
from rally_recall import proposals, samples, spaces


def trials(rows, lo, hi):
    """Pass only neighboring boundaries to the search, even on the first or last rally."""
    if len(rows) < 2 or not (0 <= lo < hi and isfinite(hi)):
        raise ValueError("need a bounded segment with at least two rallies")
    clean = []
    prev = lo
    for row in rows:
        if not prev <= row["start"] < row["end"] <= hi:
            raise ValueError("expected ordered, non-overlapping rallies inside the segment")
        prev = row["end"]
        clean.append(dict(start=row["start"], end=prev, set=1, before=[0, 0], after=[0, 0]))

    def windows(remaining):
        for gap in spaces(remaining, hi):
            if gap["end"] > lo:
                yield dict(gap, start=max(lo, gap["start"]))

    for gap in windows(clean):
        yield None, gap
    for i, hidden in enumerate(clean):
        # The 45 s cap on opening/tail searches can miss a whole rally.
        gap = next((g for g in windows(clean[:i]+clean[i+1:])
                    if g["start"] < hidden["end"] and g["end"] > hidden["start"]), None)
        yield hidden, gap


def compare(rows, lo, hi, get_times):
    report = {name: dict(hidden=0, found=0, full=0, pauses=0, alerts=0, seconds=0.)
              for name in ("strict", "extended")}
    for hidden, gap in trials(rows, lo, hi):
        times = get_times(gap) if gap else []
        for name, propose in (("strict", proposals), ("extended", extended_proposals)):
            counts = report[name]
            clips = propose(times, gap) if gap else []
            if hidden is None:
                counts["pauses"] += 1
                counts["alerts"] += bool(clips)
                counts["seconds"] += sum(c["end"]-c["start"] for c in clips)
                continue
            counts["hidden"] += 1
            start, end = hidden["start"], hidden["end"]
            # Padding that happens to overlap the hidden play is insufficient.
            supported = [c for c in clips if any(start <= t <= end and arc["lo"] <= t <= arc["hi"]
                                                 for arc in c["arcs"] for t in times)]
            counts["found"] += any(c["start"] <= (start+end)/2 <= c["end"] for c in supported)
            counts["full"] += any(c["start"] <= start and end <= c["end"] for c in supported)
    for result in report.values():
        result["seconds"] = round(result["seconds"], 3)
    return report


def seconds(value):
    # Stored observations distinguish JSON integers from floating-point timestamps.
    t = float(value)
    return int(t) if t.is_integer() else t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("intervals", type=Path, help="JSON list of start/end times in seconds")
    parser.add_argument("--start", type=seconds, required=True)
    parser.add_argument("--end", type=seconds, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cached-only", action="store_true")
    args = parser.parse_args()
    rows = json.loads(args.intervals.read_text(encoding="utf-8"))
    lock = digest(args.video)

    def get_times(gap):
        frames = samples(args.video, lock, gap, args.cache, args.cached_only)
        times = airborne(frames, [])
        if not extended_proposals(times, gap):
            return times
        mask = exclusions(args.video, lock, max(0, gap["start"]-60),
                          min(args.end, gap["end"]+60), args.cache, args.cached_only)
        return airborne(frames, mask)

    report = compare(rows, args.start, args.end, get_times)
    if lock != digest(args.video):
        raise ValueError("video changed during evaluation")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
