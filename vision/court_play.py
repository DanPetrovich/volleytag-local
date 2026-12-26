"""Cross-check a referee cue with airborne motion and independent score observations."""

from math import hypot

from referee_signal import active_end


def plausible(a, b, c):
    """Three frames of a moving yellow object high over the floor, near constant velocity."""
    for x, y, q in b:
        if y > 135 or q < .24:
            continue
        for u, v, p in a:
            if p < .2 or not 4 < hypot(u-x, v-y) < 80:
                continue
            for r, s, f in c:
                if f >= .2 and hypot(r-u, s-v) >= 11 and hypot(r+u-2*x, s+v-2*y-2) < 9:
                    return True
    return False


def airborne(frames, blocked):
    times = []
    for a, b, c in zip(frames, frames[1:], frames[2:]):
        if c["t"]-a["t"] > .21 or any(lo <= c["t"] and hi >= a["t"] for lo, hi in blocked):
            continue
        if plausible(a["balls"], b["balls"], c["balls"]):
            times.append(b["t"])
    return times


def flights(times, start, stop):
    groups = []
    for t in times:
        if not start <= t < stop:
            continue
        if not groups or t-groups[-1][-1] > .56:
            groups.append([])
        groups[-1].append(t)
    return [dict(lo=g[0], hi=g[-1], support=len(g)) for g in groups if len(g) >= 3]


def estimate(start, next_start, signals, updates, times, wall=None):
    """No known end, player contacts or forecast score allowed here. Never a cutting rule."""
    limit = min(start+40, next_start-.6) if next_start is not None else start+40
    arcs = flights(times, start-.5, limit)
    cue = active_end(signals, start, next_start)
    cause = "referee" if cue else "unknown"
    end = cue["estimate"] if cue else None
    if cue and cue["signal"]["frames"] == 1:
        t = cue["signal"]["t"]
        if any(t < f["lo"] < t+2 and f["hi"] > t+.6 for f in arcs):
            cue = active_end([e for e in signals if e["t"] > t], start, next_start)
            end = cue["estimate"] if cue else None
            cause = "later_referee" if cue else "unknown"
    # Stop looking at score updates before the next serve. Two updates can mean a correction.
    ticks = [a["t"] for a in updates if start+1.1 <= a["t"] < limit]
    tick = ticks[0] if len(ticks) == 1 else None
    source = "graphic"
    if wall and wall["status"] == "increment":
        before, after = wall["states"]
        if after["lo"]-before["hi"] <= 1.6 and start+1.1 <= after["lo"] < limit:
            tick, source = after["lo"], "wall"
    if tick is not None:
        prior = [a for a in arcs if a["lo"] < tick-.3 and tick-5 <= a["hi"] <= tick+.3]
        if prior and (end is None or end > tick+.7):
            end = max(start+1.2, min(tick, .5*(tick-1.6+prior[-1]["hi"]+.9)))
            cause = "flight_"+source
    if end is not None and arcs and cause in ("referee", "later_referee"):
        # A long sweep can have a late midpoint. Use the onset only where flight
        # stopped before that onset. An immediate signal can also be a short serve.
        gesture = cue["signal"]
        if end < start+1.2 and any(f["lo"] <= start+1 for f in arcs):
            end, cause = start+1.2, "short_flight"
        elif (gesture["hi"]-gesture["lo"] >= 2 and
              any(gesture["lo"]-4 <= f["hi"] <= gesture["lo"] for f in arcs) and
              not any(f["lo"] <= end and f["hi"] > gesture["lo"] for f in arcs)):
            end, cause = max(start, gesture["lo"]-.5), "flight_gesture_onset"
    chain = []
    for arc in arcs:
        if arc["lo"]-(chain[-1]["hi"] if chain else start) > 3.5:
            break
        chain.append(arc)
    if chain and sum(f["support"] for f in chain) >= 5:
        last = chain[-1]["hi"]
        if end is None or end-last > 4 and cause != "flight_wall":
            end, cause = max(start+1.2, last+1.), "flight_pause"
    if end is not None and next_start is not None and end >= next_start:
        end, cause = None, "unknown"
    return dict(estimate=round(end, 3) if end is not None else None, basis=cause, flights=arcs)
