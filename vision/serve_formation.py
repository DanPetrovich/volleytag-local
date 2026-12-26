"""Look for a prepared court breaking into play without a detected ball."""

from copy import deepcopy
from math import hypot
from statistics import median


def pulses(frames):
    """Rank sustained rises at 10 Hz. Exclude freezes, hard cuts and discontinuities."""
    candidates = []
    for i in range(17, len(frames)-18):
        window = frames[i-17:i+19]
        if any(not .05 < b["t"]-a["t"] < .16 for a, b in zip(window, window[1:])):
            continue
        activity = [r["motion"] for r in window]
        low, high = median(activity[:14]), median(activity[-14:])
        if (150 < low <= 5100 and 4200 <= high < 19000 and high >= 1.58*low
                and max(activity) < 28000 and min(activity) > 10):
            candidates.append(((high-low)/(low+2300), frames[i]["t"]))
    peaks = []
    for _, t in sorted(candidates, reverse=True):
        if all(abs(t-x) > 4 for x in peaks):
            peaks.append(t)
    return sorted(peaks)


def lineup(frame, near):
    # Foot positions on the 640x360 reference. Leave out officials and the bench.
    return [(x, y, h) for x, y, h in frame if 104 < x < 536 and 105 <= y <= 336
            and 23 < h < 166 and (y >= 165) == near]


def displacement(player, group):
    """Distance to the nearest occupied spot in units of player height."""
    x, y, h = player
    return min(hypot(x-u, y-v)/max(h, 43) for u, v, _ in group)


def reaction(rows, near):
    before, ready, middle, launch, first, last = (lineup(row, near) for row in rows)
    if (not before or not middle or not launch or min(len(ready), len(first), len(last)) < 2
            or max(x for x, _, _ in ready)-min(x for x, _, _ in ready) < 95):
        return 0, 0
    stable = [p for p in ready if displacement(p, before) <= .2]
    moved = sum(displacement(p, first) > .14 and displacement(p, last) > .23 for p in stable)
    return len(stable), moved


def collective(rows):
    """Allow a partly hidden far side, but require preparation on both sides."""
    a, near = reaction(rows, True)
    b, far = reaction(rows, False)
    return (min(a, b) >= 1 and a+b >= 6
            and near+far >= (3 if min(near, far) else 4))


def starts(frames, scan=None):
    """Without a layout scan, expose the first stage for a separate recall audit."""
    # The activity change usually trails the serve. This is a review anchor,
    # not a measured contact time or evidence about a specific player.
    return [round(t-.3, 5) for t in pulses(frames) if scan is None or collective(scan(t))]


def live(stamps, blocked):
    """A replay touching any part of the evidence window invalidates the cue."""
    return [t for t in stamps if not any(a <= t+2.2 and b >= t-1.5 for a, b in blocked)]


def windows(stamps, gap, original, *, verified=None):
    """Union for playback only. Keep independent evidence for evaluation."""
    if not stamps:
        return original
    added = [dict(start=max(gap["start"], round(t-3, 3)),
                  end=min(gap["end"], round(t+6, 3)), arcs=[], onsets=[t]) for t in stamps]
    merged = []
    for clip in sorted(deepcopy(original)+added, key=lambda x: x["start"]):
        if not merged or clip["start"] > merged[-1]["end"]:
            merged.append(clip)
        else:
            prev = merged[-1]
            prev["end"] = max(prev["end"], clip["end"])
            prev["arcs"].extend(clip["arcs"])
            prev.setdefault("onsets", []).extend(clip.get("onsets", []))
        if merged[-1].get("onsets"):
            merged[-1]["route"] = "formation"
    if verified is not None:
        for clip in merged:
            unverified = [t for t in clip.get("onsets", []) if t not in verified]
            if unverified:
                clip.update(route="motion", unverified=unverified)
    return merged
