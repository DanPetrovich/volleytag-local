"""Cross-check a delayed broadcast update using score frames on both sides of a pause."""

from statistics import median


def stable(frames, lo, hi, blocked):
    """Last settled three-frame reading in the given half-open interval."""
    readings = []
    for frame in frames:
        if not lo <= frame["t"] < hi:
            continue
        if not frame["rows"] or any(a <= frame["t"] <= b for a, b in blocked):
            readings = []
            continue
        readings.append(frame)
        if len(readings) < 3 or readings[-1]["t"]-readings[-3]["t"] > .41:
            continue
        masks = [tuple(int(h, 16) for h in row["rows"]) for row in readings[-3:]]
        if all(max((x ^ y).bit_count() for x in group for y in group) <= 32 for group in zip(*masks)):
            yield readings[-2]["t"], masks


def followup(frames, report, next_start, team_row, blocked):
    if (team_row is None or report["changes"] or not report["readings"]
            or "end" not in report["gestures"]):
        return None
    start, end = report["start"], report["end"]
    limit = min(next_start, max(start+40, end+8)) if next_start is not None else end+8
    after = max(end+2, report["gestures"]["end"]["t"])
    first = list(stable(frames, start, end, blocked))
    last = list(stable(frames, after, limit, blocked))
    if not first or not last:
        return None
    before_t, before = first[-1]
    after_t, later = last[-1]
    diffs = [median((x ^ y).bit_count() for x in a for y in b)
             for a, b in zip(zip(*before), zip(*later))]
    if max(diffs) < 44 or min(diffs) > 23:
        return None
    row = "top" if diffs[0] > diffs[1] else "bottom"
    side = "team" if row == team_row else "opponent"
    return dict(before=before_t, after=after_t, row=row, agrees=side == report["readings"])
