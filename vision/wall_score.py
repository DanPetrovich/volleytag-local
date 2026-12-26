"""Read two bright, condensed digit fields on a fixed dark wall display."""

from wall_calibration import match
from court_view import regions


def samples(frames, boxes, blocked, atlas):
    """Median of consecutive half-seconds. Never bridge a broadcast cut."""
    import numpy as np
    fields = regions(boxes)
    if not fields:
        return
    group = []
    for row in frames:
        t = row["t"]
        if any(a <= t <= b for a, b in blocked):
            group = []
            continue
        if group and t-group[-1]["t"] > .11:
            group = []
        group.append(row)
        if len(group) < 5:
            continue
        values, masks = [], []
        for i, (x, y, r, b) in enumerate(fields):
            parts = [np.frombuffer(bytes.fromhex(f["wall"][i]), np.uint8) for f in group]
            sample = np.median(parts, axis=0).reshape(b-y, r-x)
            values.append(match(sample, atlas))
            masks.append(int.from_bytes(np.packbits(sample >= 151).tobytes(), "big")
                         if values[-1] is not None else None)
        lo, group = group[0]["t"], []
        yield dict(lo=lo, hi=t, score=values, masks=masks)


def plateaus(windows):
    """Require the same pair on consecutive windows."""
    out = []
    for window in windows:
        lo, t, values = (window[k] for k in ("lo", "hi", "score"))
        if None in values:
            continue
        if out and out[-1]["score"] == values and lo-out[-1]["hi"] <= .11:
            out[-1]["hi"] = t
        else:
            out.append(dict(lo=lo, hi=t, score=values))
    return [s for s in out if s["hi"]-s["lo"] > .85]


def distances(a, b):
    return [(x ^ y).bit_count()/max(1, (x | y).bit_count()) for x, y in zip(a, b)]


def patches(windows):
    """Cross-check readable fields for contradictory pixel changes."""
    out = []
    for a, b in zip(windows, windows[1:]):
        if (b["lo"]-a["hi"] > .11 or None in a["masks"] or None in b["masks"]
                or max(distances(a["masks"], b["masks"])) > .08):
            continue
        out.append(dict(t=round((a["hi"]+b["lo"])/2, 4), masks=a["masks"]))
    return out


def changed_field(stable, lo, hi):
    """A stable isolated image change does not establish a numeric increment."""
    within = [r for r in stable if lo <= r["t"] < hi]
    transitions = []
    for a, b in zip(within, within[1:]):
        delta = distances(a["masks"], b["masks"])
        if max(delta) <= .10:
            continue
        if b["t"]-a["t"] > 15 or min(delta) > .08 or max(delta) < .16:
            return None
        transitions.append(dict(field=("left" if delta[0] > delta[1] else "right"),
                                before=a["t"], after=b["t"]))
    return transitions[0] if len(transitions) == 1 else None


def step(a, b):
    delta = [y-x for x, y in zip(a, b)]
    if delta == [1, 0]:
        return "left"
    if delta == [0, 1]:
        return "right"
    return None


def evidence(runs, lo, hi, team_side=None):
    """Keep simultaneous changes, corrections and unreadable intervals unassigned."""
    if team_side not in (None, "left", "right"):
        raise ValueError("invalid wall side")
    reads = []
    for r in runs:
        begin, end = max(lo, r["lo"]), min(hi, r["hi"])
        if end-begin < .45:
            continue
        if reads and reads[-1]["score"] == r["score"]:
            reads[-1]["hi"] = end
        else:
            reads.append(dict(lo=begin, hi=end, score=r["score"]))
    out = dict(states=reads, status="unreadable", change=None, side=None)
    if len(reads) == 1:
        out["status"] = "one_score"
    if len(reads) >= 2:
        out["status"] = "ambiguous"
    if len(reads) == 2:
        a, b = reads
        which = step(a["score"], b["score"])
        if which and b["lo"]-a["hi"] <= 15:
            out.update(status="increment", change=which)
            if team_side:
                out["side"] = "team" if which == team_side else "opponent"
    return out
