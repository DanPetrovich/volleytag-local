"""Join the four views as read-only evidence. Never promote a personal action."""

from court_play import airborne, estimate, flights
from wall_score import changed_field, evidence, patches, plateaus, samples


def side_map(values):
    out = {}
    for value in values or ():
        key, _, side = value.partition("=")
        if not key.isdecimal() or int(key) < 1 or int(key) in out or side not in ("left", "right"):
            raise ValueError("use one SET=left or SET=right per set")
        out[int(key)] = side
    return out


def agreement(report, wall):
    """Report conflicts even when a previous comparison gave a plausible winner."""
    visual = wall["side"]
    graphic = report["graphic"]
    delayed = report["delayed"]
    prior = report["readings"]
    if wall["status"] in ("ambiguous", "conflict") or report["status"] in ("multiple_changes", "conflict"):
        return "review"
    if delayed and not delayed["agrees"]:
        return "review"
    if not visual:
        return "unconfirmed"
    if (graphic and graphic != visual) or (prior and prior != visual):
        return "conflict"
    return "consistent" if prior else "wall_only"


def opening(gap, times, wall, after_return=None):
    """Keep the original interval and all candidates, even with no visible flight."""
    checks = []
    for i, item in enumerate(gap["candidates"]):
        t = item["signal"]["t"]
        arcs = flights(times, item["start"], min(t+.2, item["end"]))
        live = bool(arcs and t-arcs[-1]["hi"] <= 4.5)
        score = False
        # A replay can show an entirely different score. Only compare within the
        # already selected return to court, retaining the full window separately.
        local = after_return if after_return and i == gap["after_return"] else wall
        if local["status"] == "increment":
            a, b = local["states"]
            score = a["hi"] <= t+3 and b["lo"] >= t-3 and b["lo"]-a["hi"] <= 5
        broadcast = any(t-1 <= u["t"] < t+6 for u in gap["changes"])
        checks.append(dict(index=i, flights=arcs, near_signal=live, nearby_wall=score,
                           nearby_graphic=broadcast, inspect_first=live and (score or broadcast)))
    return dict(wall=wall, after_return=after_return, candidates=checks,
                inspect_first=[a["index"] for a in checks if a["inspect_first"]])


def audit(rows, results, gaps, frames, boxes, sides, blocked, signals, updates, atlas):
    times = airborne(frames, blocked)
    windows = list(samples(frames, boxes, blocked, atlas))
    runs, stable = plateaus(windows), patches(windows)

    def check(lo, hi, game):
        wall = evidence(runs, lo, hi, sides.get(game))
        field = changed_field(stable, lo, hi)
        wall["patch"] = field
        if field and wall["change"] and field["field"] != wall["change"]:
            wall.update(status="conflict", side=None)
        return wall

    following = {a["id"]: b["start"] for a, b in zip(rows, rows[1:])}
    reports = []
    for r in results:
        start = r["start"]
        nxt = following.get(r["id"])
        limit = min(start+40, nxt-.6) if nxt is not None else start+40
        wall = check(start, limit, r["set"])
        diagnostic = estimate(start, nxt, signals, updates, times, wall)
        reports.append(dict(id=r["id"], wall=wall, agreement=agreement(r, wall),
                            diagnostic=diagnostic))
    pending = []
    for gap in gaps:
        panel = check(gap["start"], gap["end"], gap["set"])
        index = gap["after_return"]
        after = None
        if index is not None:
            item = gap["candidates"][index]
            after = check(item["start"], item["end"], gap["set"])
        pending.append(dict(id=gap["id"], **opening(gap, times, panel, after)))
    return dict(review_only=True, fields=boxes, team_side={str(k): v for k, v in sides.items()},
                rows=reports, openings=pending)
