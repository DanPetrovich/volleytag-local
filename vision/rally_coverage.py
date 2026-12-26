"""An opt-in second pass over blank time and partial views. Never assign points."""

from rally_recall import playlist, proposals, scan_bounds


def extended_proposals(times, gap):
    """Retain the strict pass and search for sparse airborne cues inside longer pauses."""
    clips = proposals(times, gap)
    lo, hi = scan_bounds(gap)
    if hi-lo < 12:
        return clips
    groups = []
    for t in times:
        if not lo <= t < hi:
            continue
        if not groups or t-groups[-1][-1] > 2.5:
            groups.append([])
        groups[-1].append(t)
    for group in groups:
        if len(group) < 3 or group[-1] < lo+2 or group[0] > hi-2:
            continue
        # A burst at the edge might belong to the previous point or the next serve.
        arc = dict(lo=group[0], hi=group[-1], support=len(group), sparse=True)
        clips.append(dict(start=max(gap["start"], round(group[0]-6, 3)),
                          end=min(gap["end"], round(group[-1]+6, 3)), arcs=[arc]))
    merged = []
    for clip in sorted(clips, key=lambda c: c["start"]):
        if merged and clip["start"] <= merged[-1]["end"]:
            prev = merged[-1]
            prev["end"] = max(prev["end"], clip["end"])
            prev["arcs"].extend(clip["arcs"])
        else:
            merged.append(clip)
    return merged


def visible_contacts(row, views):
    """Require two distinct matches inside the visible part, with no reuse of a timestamp."""
    if row["decision"] != "review" or not row.get("partial") or row.get("gap"):
        return []
    def usable(event):
        return (event["action"] not in ("block", "serve", "other") and
                row["start"]+.5 <= event["time_s"] <= row["end"]-.5)

    pairs = []
    for i, a in enumerate(views[0]):
        for j, b in enumerate(views[1]):
            if not (usable(a) and usable(b)) or a["action"] != b["action"]:
                continue
            delta = abs(a["time_s"]-b["time_s"])
            if delta <= .5:
                pairs.append((delta, i, j, (a["time_s"]+b["time_s"])/2))
    hits = []
    used_a, used_b = set(), set()
    for _, i, j, t in sorted(pairs):
        if i in used_a or j in used_b or any(abs(t-u) < 1.5 for u in hits):
            continue
        hits.append(t)
        used_a.add(i)
        used_b.add(j)
    return sorted(hits) if len(hits) >= 2 else []


def coverage_playlist(rows, gaps, views):
    """Keep the selection and the review queue independent, even when they overlap."""
    result = playlist(rows, gaps)
    for row in rows:
        key = row["id"]
        times = visible_contacts(row, views[key])
        if times:
            result["extras"].append(dict(id=key, time=times[0], times=times))
            result["items"].append(dict(id=key, game=row["set"], start=row["start"],
                                        end=row["end"], reason="partial", focus=times[0], times=times))
    result["items"].sort(key=lambda c: c["start"])
    return result


def coverage_counts(rows, items, known):
    """For offline evaluation only. Never count a reviewed rally as an exclusion."""
    ids = {r["id"] for r in rows}
    if not known or len(ids) != len(rows):
        raise ValueError("need a unique timeline and a separate reference")
    kept = {r["id"] for r in rows if r["decision"] == "keep"}
    review = {r["id"] for r in rows if r["decision"] == "review"}
    picks = [c["id"] for c in items if "id" in c]
    included = set(picks)
    if not kept <= included <= kept | review or len(picks) != len(included):
        raise ValueError("playlist must retain original choices and cannot promote excluded rows")
    return dict(reference=len(known), automatic=len(known & kept),
                suggested=len(known & (included-kept)), review_only=len(known & (review-included)),
                excluded=sorted((known & ids) - included - review), outside=sorted(known-ids))
