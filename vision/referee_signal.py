"""Localize raised arms and interpret them only in the context of live play."""

from math import hypot


def arms(frame):
    """Choose one torso at the chair. Coordinates relative to the shoulders, in torso lengths."""
    candidates = []
    for person in frame["people"]:
        joints = person["joints"]
        a, b = joints[5:7]
        x, y = (a[0]+b[0])/2, (a[1]+b[1])/2
        height = (joints[11][1]+joints[12][1])/2-y
        if not 16 < height < 68 or abs(x-112) > 43 or abs(y-83) > 32:
            continue
        cost = hypot(x-112, y-83)/80-person["score"]
        positions = []
        for elbow, (u, v, q) in zip(joints[7:9], joints[9:11]):
            if q > .27:
                positions.append(tuple(round(d/height, 2) for d in (u-x, v-y, elbow[1]-y)))
        candidates.append((cost, positions))
    return min(candidates)[1] if candidates else []


def gestures(frames, excluded=()):
    """One event per burst. Keep short sweeps, including a hand seen nearly head-on."""
    groups = []
    for frame in frames:
        t = frame["t"]
        if any(lo <= t <= hi for lo, hi in excluded):
            continue
        active = [(x, y) for x, y, e in arms(frame)
                  if (e < .50 and y <= .435 or x < -.55 and e < .46 or y < .31
                      or abs(x) > 1.12 and e < .50 and y < .69)]
        if not active:
            continue
        if (not groups or t-groups[-1][-1][0] > .81
                or any(groups[-1][-1][0] < lo <= t for lo, hi in excluded)):
            groups.append([])
        groups[-1].append((t, active))
    events = []
    for group in groups:
        if len(group) < 2 and not any(y <= .41 or abs(x) > 1.20 for x, y in group[0][1]):
            continue
        lo, hi = group[0][0], group[-1][0]
        events.append(dict(t=round((lo+hi)/2, 4), lo=lo, hi=hi, frames=len(group)))
    return events


def active_end(events, start, next_start=None):
    """Blind to end labels, scores, contacts and the next gesture's type."""
    limit = min(start+40, next_start-.6) if next_start is not None else start+40
    for event in events:
        if start+1.1 <= event["t"] < limit:
            return dict(signal=event, estimate=round(max(start, event["t"]-1.5), 4))
    return None


def contextual(events, rows):
    """Check existing video boundaries. Prefer at most one role per detected gesture."""
    pairs = []
    for i, row in enumerate(rows):
        for j, event in enumerate(events):
            t = event["t"]
            if row["start"]-8 <= t <= row["start"]-.6 and (not i or t > rows[i-1]["end"]):
                pairs.append((abs(t-row["start"]+4.3)-.13*min(event["frames"], 5), i, "serve", j))
            if row["end"]-.4 <= t <= row["end"]+4.2 and t > row["start"]:
                if i+1 == len(rows) or t < rows[i+1]["start"]:
                    pairs.append((abs(t-row["end"]-1.5)-.13*min(event["frames"], 5), i, "end", j))
    used = set()
    result = [{} for _ in rows]
    for _, i, role, j in sorted(pairs):
        if j in used or role in result[i]:
            continue
        # A serve authorization must follow the end signal of the previous point.
        if role == "serve" and i and "end" in result[i-1] and result[i-1]["end"]["t"] >= events[j]["t"]:
            continue
        if role == "end" and i+1 < len(rows) and "serve" in result[i+1]:
            if result[i+1]["serve"]["t"] <= events[j]["t"]:
                continue
        used.add(j)
        result[i][role] = events[j]
    return result
