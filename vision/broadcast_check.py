"""Conservative, read-only decisions about continuity of a volleyball broadcast."""

from bisect import bisect_left

from court_view import RATE


def interruptions(frames, spans):
    """Distinguish a missing sample from a near-still court. Never join separate scans."""
    clocks = [f["t"] for f in frames]
    windows = []
    for lo, hi in spans:
        if windows and windows[-1][1] == lo:
            windows[-1][1] = hi
        else:
            windows.append([lo, hi])
    issues = []

    def mark(kind, start, end):
        start, end = round(start, 3), round(end, 3)
        if issues and issues[-1]["kind"] == kind and start <= issues[-1]["end"]+.01:
            issues[-1]["end"] = max(issues[-1]["end"], end)
        else:
            issues.append(dict(kind=kind, start=start, end=end))

    for lo, hi in windows:
        previous, recent = lo, []
        for f in frames[bisect_left(clocks, lo):bisect_left(clocks, hi)]:
            t = f["t"]
            if t-previous > 3.5/RATE:
                mark("missing", previous, t)
                recent = []
            previous = t
            # The existing 10 Hz crop measures changed pixels inside the playing area.
            # An animating overlay, a moving ball or a visible referee is not required.
            recent.append((t, f["motion"] <= 6))
            recent = recent[-2*RATE:]
            if len(recent) >= RATE and all(x[1] for x in recent[-RATE:]):
                mark("still", max(lo, recent[-RATE][0]-.5/RATE), min(hi, t+.5/RATE))
            elif (len(recent) == 2*RATE and sum(x[1] for x in recent) >= 1.4*RATE
                  and all(any(not x[1] for x in recent[n:n+RATE]) for n in range(RATE+1))):
                mark("stutter", max(lo, recent[0][0]-.5/RATE), min(hi, t+.5/RATE))
        if hi-previous > 3.5/RATE:
            mark("missing", previous, hi)
    return issues


def overlaps(issues, lo, hi):
    return [i for i, issue in enumerate(issues) if issue["start"] < hi and issue["end"] > lo]


def paired(row, key):
    a, b = row.get("a"), row.get("b")
    if a and b and a[key] == b[key]:
        return a[key]
    return None


def between(rows, selected):
    """Score discrepancies inside a set warrant review, even without an obvious new rally."""
    for left, right in zip(rows, rows[1:]):
        if left["set"] != right["set"] or not selected.intersection((left["id"], right["id"])):
            continue
        a, b = paired(left, "after"), paired(right, "before")
        if a is not None and b is not None and a != b:
            yield dict(previous=left["id"], following=right["id"], start=left["end"],
                       end=right["start"], before=a, after=b, review=True)


def decision(row, report, court, team_side, issues, next_start=None):
    """Check the entire observed score change, not just which side moved."""
    wall = court["wall"]
    reasons, support = [], []
    expected = [paired(row, key) for key in ("before", "after")]
    if not report["readings"] or None in expected:
        reasons.append("unsettled_readings")
    if report["status"] in ("multiple_changes", "conflict"):
        reasons.append("graphic_conflict")
    if report["winner"]:
        support.append("graphic")
    delayed = report["delayed"]
    if delayed:
        if delayed["agrees"]:
            support.append("delayed_graphic")
        else:
            reasons.append("graphic_conflict")
    if wall["status"] in ("conflict", "ambiguous"):
        reasons.append("ambiguous_wall")
    elif wall["status"] == "increment" and team_side:
        seen = [s["score"] if team_side == "left" else s["score"][::-1] for s in wall["states"]]
        if seen != expected or wall["side"] != report["readings"]:
            reasons.append("wall_mismatch")
        else:
            support.append("wall")

    # An interruption after the last piece of evidence cannot invalidate that evidence.
    until = max([row["end"]] + [e["t"] for e in report["changes"]])
    if delayed:
        until = max(until, delayed["after"])
    if wall["status"] == "increment":
        until = max(until, wall["states"][-1]["lo"]+1)
    if next_start is not None:
        until = min(until, next_start)
    breaks = overlaps(issues, row["start"], until)
    if breaks:
        reasons.append("interrupted")
    if not support:
        reasons.append("no_score_support")
    return dict(id=row["id"], status="review" if reasons else "supported",
                side=None if reasons else report["readings"], evidence=support,
                reasons=reasons, interruptions=breaks)


def opening(gap, court, issues, team_side=None):
    """Retain every candidate. A broken picture makes a candidate uncertain, not negative."""
    out = []
    for item, cue in zip(gap["candidates"], court["candidates"], strict=True):
        breaks = overlaps(issues, item["start"], item["end"])
        wall = court["after_return"] if cue["index"] == gap["after_return"] else court["wall"]
        mismatch = False
        if team_side and wall and cue["nearby_wall"] and wall["status"] == "increment":
            end = wall["states"][-1]["score"]
            score = end if team_side == "left" else end[::-1]
            mismatch = any(s != score for s in gap["scores"])
        if breaks:
            reason = "interrupted"
        elif not cue["near_signal"]:
            reason = "no_flight_support"
        elif mismatch or wall and wall["status"] in ("conflict", "ambiguous"):
            reason = "ambiguous_wall"
        elif not cue["inspect_first"]:
            reason = "no_score_support"
        else:
            reason = "review_first"
        out.append(dict(index=cue["index"], reason=reason, interruptions=breaks))
    return dict(id=gap["id"], review=True, candidates=out,
                interruptions=overlaps(issues, gap["start"], gap["end"]),
                inspect_first=[r["index"] for r in out if r["reason"] == "review_first"])


def check(rows, reports, gaps, audit, frames, spans, duration=None):
    issues = interruptions(frames, spans)
    # Do not count extra look-ahead beyond EOF as a missing part of the recording.
    # A rally or an opening that itself extends past EOF does need a warning.
    last_end = max((item["end"] for item in reports + gaps), default=0)
    if duration is not None and last_end > duration:
        issues.append(dict(kind="truncated", start=duration, end=last_end))
    by_id = {r["id"]: r for r in rows}
    following = {a["id"]: b["start"] for a, b in zip(rows, rows[1:])}
    jumps = list(between(rows, {r["id"] for r in reports}))
    incoming = {item["following"] for item in jumps}
    checked = []
    for report, court in zip(reports, audit["rows"], strict=True):
        row = by_id[report["id"]]
        side = audit["team_side"].get(str(row["set"]))
        result = decision(row, report, court, side, issues, following.get(row["id"]))
        if row["id"] in incoming:
            result.update(status="review", side=None)
            result["reasons"].append("score_gap_before")
        checked.append(result)
    pending = [opening(g, c, issues, audit["team_side"].get(str(g["set"])))
               for g, c in zip(gaps, audit["openings"], strict=True)]
    return dict(review_only=True, interruptions=issues, rows=checked, openings=pending,
                score_gaps=jumps)
