"""Compare motion in offline player 51 CSV files. No video or model needed."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from player51_shoes import motion_state
from player51_trajectory import distance, state


def read_box(row, prefix):
    fields = [row[prefix + name] for name in ("x1", "y1", "x2", "y2")]
    if not any(fields):
        return None
    box = {"box": list(map(float, fields))}
    state(box, 0.)
    return box


def excursion(times, boxes):
    """The middle point strays from the path between two close endpoints."""
    a, b, c = boxes
    if distance(state(a, 0.), state(c, 0.)) > .40:
        return False
    weight = (times[1]-times[0])/(times[2]-times[0])
    expected = [x+(y-x)*weight for x, y in zip(a["box"], c["box"])]
    return distance(state({"box": expected}, 0.), state(b, 0.)) > .40


def measure(rows, *, flow=False):
    """Count transitions within segments only, using the same boundaries on both paths."""
    names = ("trajectory", "flow") if flow else ("original", "trajectory")
    baseline, candidate = ("trajectory_", "flow_") if flow else ("", "trajectory_")
    counts = {name: Counter(frames=0, positions=0, pairs=0, jumps=0, returns=0)
              for name in names}
    times, before, after = [], [], []
    for row in rows:
        t = float(row["time_s"])
        if not math.isfinite(t):
            raise ValueError("expected finite times")
        original = read_box(row, baseline)
        proposal = read_box(row, candidate)
        if bool(original) != bool(proposal):
            raise ValueError("coverage changed")
        if row["trajectory_motion"] == "start" or not proposal or (times and t-times[-1] > .75):
            times, before, after = [], [], []
        if times and t <= times[-1]:
            raise ValueError("expected increasing times within a segment")
        for metrics in counts.values():
            metrics.update(frames=1, positions=int(bool(proposal)))
        if not proposal:
            continue
        times = times[-2:] + [t]
        before = before[-2:] + [original]
        after = after[-2:] + [proposal]
        if len(times) < 2:
            continue
        for name, path in zip(names, (before, after)):
            jump = motion_state(times, path, len(times)-1) == "jump"
            back = len(times) == 3 and excursion(times, path)
            counts[name].update(pairs=1, jumps=int(jump), returns=int(back))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", action="store_true", help="compare trajectory to video estimates")
    parser.add_argument("files", nargs="+", type=Path, help="CSV generated with --trajectory")
    args = parser.parse_args()
    totals = {}
    for path in args.files:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = csv.DictReader(handle)
            if "trajectory_motion" not in (rows.fieldnames or []):
                parser.error("generate the CSV with --trajectory first")
            if args.flow and "flow_motion" not in rows.fieldnames:
                parser.error("generate the CSV with player51_flow.py first")
            for name, metrics in measure(rows, flow=args.flow).items():
                totals.setdefault(name, Counter()).update(metrics)
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
