"""Extra playback suggestions, independent of user labels and official scoring."""

from court_play import airborne, flights
from court_view import observe
from night_referee import exclusions


def aligned_touch(row):
    """Two distinct machine views must point to the same contact in a full rally."""
    if row["decision"] != "review" or row.get("partial") or row.get("gap"):
        return None
    clocks, votes = {}, {}
    for item in row["readings"]:
        name = item["name"].split(" · ")[0]
        if name in ("ИИ 1", "ИИ 2", "Повтор", "Доп. просмотр"):
            group = clocks
        elif name in ("По игроку", "По мячу"):
            group = votes
        else:
            continue
        if name in group:
            raise ValueError("duplicate contact view")
        group[name] = item
    if row["reason"] == "boundary" and not votes:
        a = clocks.get("ИИ 1", {}).get("times", [])
        b = clocks.get("ИИ 2", {}).get("times", [])
    elif row["reason"] == "uncertain" and sorted(v["verdict"] for v in votes.values()) == ["unsure", "yes"]:
        a = next(v["times"] for v in votes.values() if v["verdict"] == "yes")
        b = [t for item in clocks.values() for t in item["times"]]
    else:
        return None
    return next((t for t in a for u in b if row["start"] <= min(t, u)
                 and max(t, u) <= row["end"] and abs(t-u) <= .5), None)


def spaces(rows, duration):
    """Check inside sets and on both sides of a set break, excluding known rallies."""
    if not rows:
        raise ValueError("no rally timeline")
    for prev, cur in zip([None]+rows, rows+[None]):
        lo = prev["end"] if prev else 0
        hi = min(duration, cur["start"]) if cur else duration
        if hi <= lo:
            continue
        if not prev or not cur or prev["set"] != cur["set"]:
            first = max(lo, hi-45) if cur else hi
            if prev:
                end = min(lo+45, first)
                if end > lo:
                    yield dict(start=lo, end=end, game=prev["set"], kind="tail", check=False)
            if cur:
                yield dict(start=first, end=hi, game=cur["set"], kind="opening",
                           check=cur["before"] != [0, 0])
        else:
            jump = prev["after"] != cur["before"] or bool(cur.get("gap"))
            yield dict(start=lo, end=hi, game=cur["set"], kind="between", check=jump)


def scan_bounds(gap):
    # The loose ball often travels back to the server right after a point.
    lo = gap["start"] + (0 if gap["kind"] == "opening" else 5)
    hi = gap["end"] - (0 if gap["kind"] == "tail" else 1.6)
    return round(lo, 5), round(hi, 5)


def proposals(times, gap):
    """A broken trajectory is common at the net. Join short arcs, never across a known play."""
    groups = []
    for arc in flights(times, *scan_bounds(gap)):
        if not groups or arc["lo"]-groups[-1][-1]["hi"] > 4.5:
            groups.append([])
        groups[-1].append(arc)
    clips = []
    for group in groups:
        count = sum(item["support"] for item in group)
        if count < 8:
            continue
        lo = max(gap["start"], round(group[0]["lo"]-5, 3))
        hi = min(gap["end"], round(group[-1]["hi"]+5, 3))
        if clips and clips[-1]["end"] >= lo:
            clips[-1]["end"] = hi
            clips[-1]["arcs"].extend(group)
        else:
            clips.append(dict(start=lo, end=hi, arcs=group))
    return clips


def samples(video, lock, gap, cache, only):
    lo, hi = scan_bounds(gap)
    frames = []
    while hi-lo >= .4:
        end = min(hi, lo+66)
        frames.extend(observe(video, lock, lo, end, None, cache, only))
        lo = end
    return frames


def extra_picks(rows):
    return [{"id": r["id"], "time": t} for r in rows if (t := aligned_touch(r)) is not None]


def sweep(video, lock, rows, duration, cache, only=False, *, coverage=False, short_play=False,
          formation=False, motion_audit=False):
    """Keep the original gaps available even if a replay mask suppresses all their cues."""
    from broadcast_check import interruptions
    if formation or motion_audit:
        from formation_view import Layouts
        from serve_formation import live as live_starts, starts, windows
        layouts = Layouts(cache, only)
        short_play = True
    if short_play:
        from short_play import short_proposals
    elif coverage:
        from rally_coverage import extended_proposals

    def propose(times, gap, frames):
        if short_play:
            return short_proposals(times, gap, frames)
        return (extended_proposals if coverage else proposals)(times, gap)

    found = []
    for gap in spaces(rows, duration):
        frames = samples(video, lock, gap, cache, only)
        cues = propose(airborne(frames, []), gap, frames) if frames else []
        issues = interruptions(frames, [scan_bounds(gap)]) if frames else []
        stamps = []
        if (formation or motion_audit) and not (gap["check"] or issues):
            verified = starts(frames, lambda t: layouts.scan(video, lock, t))
            stamps = starts(frames) if motion_audit else verified
            cues = windows(stamps, gap, cues, verified=verified)
        if not (cues or gap["check"] or issues):
            continue
        if cues:
            # Include context on either side, to see both edges of an instant replay.
            banned = exclusions(video, lock, max(0, gap["start"]-60),
                                min(duration, gap["end"]+60), cache, only)
            live = propose(airborne(frames, banned), gap, frames)
            if stamps:
                live = windows(live_starts(stamps, banned), gap, live, verified=verified)
        else:
            live = []
        found.append(dict(gap, clips=live, unfiltered=cues, interruptions=issues))
    return found


def playlist(rows, gaps):
    """Separate whole known rallies from unconfirmed play. Do not edit the answers."""
    extras = extra_picks(rows)
    clocks = {a["id"]: a["time"] for a in extras}
    items = []
    for r in rows:
        key = r["id"]
        if r["decision"] == "keep" or key in clocks:
            items.append(dict(id=key, start=r["start"], end=r["end"], game=r["set"],
                              focus=clocks.get(key), reason="aligned" if key in clocks else "kept"))
    for gap in gaps:
        if gap["check"] or gap["interruptions"]:
            # Always show a whole suspect gap, even if the ball is never visible.
            reason = "score" if gap["check"] else "interrupted"
            items.append(dict(start=gap["start"], end=gap["end"], game=gap["game"],
                              reason=reason, focus=None))
        else:
            for clip in gap["clips"]:
                route = clip.get("route")
                if route in ("formation", "motion"):
                    reason = route
                    focus = clip.get("unverified", clip["onsets"])[0]
                else:
                    reason = {"reserve": "return", "rescued": "reaction"}.get(route, "flight")
                    focus = clip["arcs"][0]["lo"]
                items.append(dict(start=clip["start"], end=clip["end"], game=gap["game"],
                                  reason=reason, focus=focus))
    return dict(extras=extras, items=sorted(items, key=lambda a: a["start"]))
