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
from short_play import short_proposals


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


def coverage(hidden, times, clips):
    """Padding that happens to overlap the hidden play is insufficient."""
    start, end = hidden["start"], hidden["end"]
    supported = [c for c in clips if any(start <= t <= end and arc["lo"] <= t <= arc["hi"]
                                        for arc in c["arcs"] for t in times)]
    return (any(c["start"] <= (start+end)/2 <= c["end"] for c in supported),
            any(c["start"] <= start and end <= c["end"] for c in supported))


def compare_cases(cases, short_play=False):
    names = ("strict", "extended", "main", "with_reserve") if short_play else ("strict", "extended")
    report = {name: dict(hidden=0, found=0, full=0, pauses=0, alerts=0, seconds=0.) for name in names}
    if short_play:
        report["main"].update(lost=0, recovered=0, lost_full=0, recovered_full=0)
    for hidden, gap, frames, times in cases:
        results = {}
        variants = dict(strict=proposals(times, gap) if gap else [],
                        extended=extended_proposals(times, gap) if gap else [])
        if short_play:
            all_clips = short_proposals(times, gap, frames) if gap else []
            variants["main"] = [c for c in all_clips if c["route"] != "reserve"]
            variants["with_reserve"] = all_clips
        for name, clips in variants.items():
            counts = report[name]
            if hidden is None:
                counts["pauses"] += 1
                counts["alerts"] += bool(clips)
                counts["seconds"] += sum(c["end"]-c["start"] for c in clips)
                continue
            counts["hidden"] += 1
            found, full = results[name] = coverage(hidden, times, clips)
            counts["found"] += found
            counts["full"] += full
        if short_play and hidden is not None:
            for i, suffix in enumerate(("", "_full")):
                old, new = results["extended"][i], results["main"][i]
                report["main"]["lost"+suffix] += old and not new
                report["main"]["recovered"+suffix] += new and not old
    for result in report.values():
        result["seconds"] = round(result["seconds"], 3)
    return report


def compare(rows, lo, hi, get_times):
    return compare_cases((h, g, [], get_times(g) if g else []) for h, g in trials(rows, lo, hi))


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
    parser.add_argument("--short-play", action="store_true", help="compare main queue and reserve")
    parser.add_argument("--max-duration", type=float, help="only hide rallies up to this many seconds")
    args = parser.parse_args()
    if args.max_duration is not None and not (0 < args.max_duration < float("inf")):
        parser.error("expected a positive duration")
    rows = json.loads(args.intervals.read_text(encoding="utf-8"))
    lock = digest(args.video)

    def observe(gap):
        if not gap:
            return [], []
        frames = samples(args.video, lock, gap, args.cache, args.cached_only)
        times = airborne(frames, [])
        cues = short_proposals(times, gap, frames) if args.short_play else extended_proposals(times, gap)
        if not cues:
            return frames, times
        mask = exclusions(args.video, lock, max(0, gap["start"]-60),
                          min(args.end, gap["end"]+60), args.cache, args.cached_only)
        return frames, airborne(frames, mask)

    cases = ((h, g, *observe(g)) for h, g in trials(rows, args.start, args.end)
             if h is None or args.max_duration is None or h["end"]-h["start"] <= args.max_duration)
    report = compare_cases(cases, args.short_play)
    if lock != digest(args.video):
        raise ValueError("video changed during evaluation")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
