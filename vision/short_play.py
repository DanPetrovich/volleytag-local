"""Review very short play using the court's response to a moving ball at 10 Hz."""

from bisect import bisect_left, bisect_right
from statistics import median

from rally_coverage import extended_proposals
from rally_recall import scan_bounds


def response(frames, clocks, t):
    """Measure preparation and reaction. Do not equate missing video with inactivity."""
    local = frames[bisect_left(clocks, t-2.5):bisect_right(clocks, t+1.6)]
    if len(local) < 20 or any(not .05 < b["t"]-a["t"] < .18 for a, b in zip(local, local[1:])):
        return None
    before, after = [], []
    for i in range(len(local)-5):
        dt = local[i+2]["t"]-t
        activity = median(r["motion"] for r in local[i:i+6])
        if dt < -.05:
            before.append(activity)
        elif dt >= .15:
            after.append(activity)
    if not before or not after:
        return None
    return min(before), max(after)


def strong_response(frames, clocks, t):
    """Require a sustained rise in activity to rescue a single airborne sighting."""
    before = frames[bisect_left(clocks, t-2.5):bisect_left(clocks, t-.3)]
    after = frames[bisect_left(clocks, t+.35):bisect_left(clocks, t+2.35)]
    if len(before) < 18 or len(after) < 17:
        return False
    change = response(frames, clocks, t)
    if change is None:
        return False
    low, high = (median(r["motion"] for r in group) for group in (before, after))
    return (100 < low and 4200 <= high < 20000 and high >= 1.7*low
            and (high >= 2*low or change[1] >= 2.4*change[0]))


def routing(frames, clocks, times):
    """A reserve decision needs a sparse flight and no evidence of a team response."""
    if len(times) >= 15:
        return "sustained"
    valid = [e for t in times if (e := response(frames, clocks, t)) is not None]
    if len(valid) < 3:
        return "uncertain"
    # Same 640x360 motion mask as court_view. A stationary formation before
    # a failed serve can be enough, even when nobody chases the ball.
    if any(low < 2600 or high >= 1.7*low for low, high in valid):
        return "reaction"
    return "reserve"


def short_proposals(times, gap, frames):
    """Preserve old windows, mark likely returns, and add independent weak flights."""
    clips = extended_proposals(times, gap)
    clocks = [r["t"] for r in frames]
    lo, hi = scan_bounds(gap)
    for clip in clips:
        signals = [t for t in times if any(a["lo"] <= t <= a["hi"] for a in clip["arcs"])]
        clip["route"] = routing(frames, clocks, signals)
    if hi-lo < 8:
        return clips
    added = []
    for t in times:
        if not lo+2 <= t <= hi-2 or any(
                a["lo"] <= t <= a["hi"] for c in clips for a in c["arcs"]):
            continue
        if not strong_response(frames, clocks, t):
            continue
        arc = dict(lo=t, hi=t, support=1, reaction=True)
        start = max(gap["start"], round(t-6, 3))
        end = min(gap["end"], round(t+6, 3))
        added.append(dict(start=start, end=end, arcs=[arc], route="rescued"))
    if not added:
        return clips
    merged = []
    for clip in sorted(clips+added, key=lambda c: c["start"]):
        if merged and clip["start"] <= merged[-1]["end"]:
            prev = merged[-1]
            prev["end"] = max(prev["end"], clip["end"])
            prev["arcs"].extend(clip["arcs"])
            prev["route"] = "rescued"
        else:
            merged.append(clip)
    return merged
