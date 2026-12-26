"""Independent attribution of a linked set or attack from the same player's later frames."""

from math import hypot
from statistics import median

from block_sweep import at
from contact_owner import extend, gap, identity, scale, votes
from landing_approach import approach
from landing_frames import CourtReadings
from receiver_actor import follow
from route_player51_temporal import iou


def depth(box, side, net):
    a, _, c, d = box
    return (d-at(net, (a+c)/2))*(1 if side == "near" else -1)


def paths(frames, point, side, net):
    """Anchor a high hand at the turn. Decide court side when the feet come down."""
    stamp = point["time_s"]
    pool = []
    for i, frame in enumerate(frames):
        dt = abs(frame["t"]-stamp)
        if dt > .125:
            continue
        for j, person in enumerate(frame["people"]):
            size = scale(person)
            if size < 60 or point["y"] > person["box"][1]+.50*size:
                continue
            distance = gap(person, point, "arm")
            if distance <= .39:
                pool.append((distance+.5*dt, i, j))
    used = set()
    for cost, i, j in sorted(pool):
        if cost > .32:
            break
        if (i, j) in used:
            continue
        path = extend(frames, follow(frames, i, j))
        hits = sum(path.get(k) == l for _, k, l in pool)
        if (hits < 2 and cost > .135) or used.intersection(path.items()):
            continue
        late = {k: l for k, l in sorted(path.items()) if .32 <= frames[k]["t"]-stamp <= .86}
        if len(late) < 4:
            continue
        settled = [frames[k]["people"][l] for k, l in late.items()]
        if median(depth(o["box"], side, net)/scale(o) for o in settled) <= .04:
            continue
        used.update(path.items())
        actor = frames[i]["people"][j]
        drop = median(o["box"][3] for o in settled)-actor["box"][3]
        yield path, late, dict(box=actor["box"], time_s=frames[i]["t"], near_frames=hits,
                               distance=round(cost, 4), foot_drop=round(drop/scale(actor), 4))


def later_window(item, point, frames):
    """Continue on the 25 Hz clock. Never cross the end of the rally."""
    if not frames:
        return None
    start = round(frames[-1]["t"]+.02, 5)
    end = min(item["end"], round(point["time_s"]+1.86, 5))
    if end-start < .16:
        return None
    centre = min(end, round(start+.82, 5))
    return dict(item, time_s=centre, start=start, end=end), dict(point, time_s=centre)


def later_reads(frames, path, tail, side, net, orange):
    """Bridge the window boundary only through reciprocal box matches."""
    start = max(path)
    joined = frames+tail
    extended = {}
    for k, j in sorted(follow(joined, start, path[start]).items()):
        if k < len(frames):
            continue
        person = joined[k]["people"][j]
        if depth(person["box"], side, net) <= 0 or person["clipped"]:
            break
        extended[k] = j
    if len(extended) < 3:
        return None
    counts = votes(joined, extended, orange)
    last = max(extended)
    return dict(votes=counts, frames=len(extended), last_s=joined[last]["t"],
                box=joined[last]["people"][extended[last]]["box"])


def read_track(frames, point, side, net, orange, tail):
    choices = list(paths(frames, point, side, net))
    if not choices:
        return None
    path, late, data = choices[0]
    if len(choices) > 1 and choices[1][2]["distance"] < data["distance"]+.07:
        return dict(player="unknown", reason="competing")
    all_votes = votes(frames, path, orange)
    after = votes(frames, late, orange)
    later = later_reads(frames, late, tail, side, net, orange) if tail else None
    target = all_votes["number51"]
    peer, other = all_votes["number57"], all_votes["other"]
    shoes, direct = all_votes["shoes"], all_votes["detector"]
    label = "unknown"
    if (peer+other < 3 and after["detector"] >= 2 and
            (after["shoes"] >= 3 or (target and direct >= 4))):
        label = "51"
    elif target < 2 and shoes < 3 and direct < 2:
        if peer >= 3 and peer > other and after["number57"] >= 2:
            label = "57"
        elif other >= 4 and other > peer:
            label = "other"
    if later:
        data["later"] = later
        more = later["votes"]
        if more["number57"] >= 3 and max(more["other"], more["number51"]) < 2:
            if label == "51" or more["shoes"] >= 3 or target >= 2 or shoes >= 3 or direct >= 2:
                return dict(data, player="unknown", reason="conflict")
            label = "57"
        elif more["number51"] >= 3 and max(more["other"], more["number57"]) < 2:
            if label in ("57", "other") or peer+other >= 3:
                return dict(data, player="unknown", reason="conflict")
            if after["detector"] >= 2 or after["shoes"] >= 3:
                label = "51"
        elif more["other"] >= 4 and label == "51":
            return dict(data, player="unknown", reason="conflict")
    return dict(data, player=label, reason="track", votes=all_votes, after=after,
                last_s=frames[max(late)]["t"], frames=len(path), late_frames=len(late))


def elsewhere(frames, readings, point, side, net, orange):
    """Follow a separate, visible #51 through the turn. Absence is never negative evidence."""
    links = []
    for frame, players in zip(frames, readings, strict=True):
        dt = frame["t"]-point["time_s"]
        if abs(dt) > .6:
            continue
        matches = []
        for person in players:
            box = person["box"]
            a, b, c, d = box
            size = scale(person)
            if depth(box, side, net) < .04*size:
                continue
            _, own, rival, other = person["number"]
            if own < .95 and not (orange and person["shoe"] >= .75):
                continue
            if max(rival, other) >= .95:
                continue
            dx = max(0., a-point["x"], point["x"]-c)
            dy = max(0., b-point["y"], point["y"]-d)
            if hypot(dx, dy) < .48*size:
                if abs(dt) <= .20:
                    return None
                continue
            matches.append(person)
        if len(matches) > 1:
            return None
        if matches:
            links.append((frame["t"], matches[0]))
    if len(links) < 3 or not links[0][0] <= point["time_s"] <= links[-1][0]:
        return None
    for (t, a), (u, b) in zip(links, links[1:]):
        if u-t > .33 or iou(a["box"], b["box"]) < .25:
            return None
    t, nearest = min(links, key=lambda x: abs(x[0]-point["time_s"]))
    if abs(t-point["time_s"]) > .10:
        return None
    return dict(box=nearest["box"], time_s=t, frames=len(links))


def check(frames, extra, point, side, net, orange, readings=None, tail=None):
    """A second pose model sees the same frames. Never add its votes to the first."""
    if side not in ("near", "far") or type(orange) is not bool:
        raise ValueError("specify team side and shoe setting")
    results = [r for f in (frames, extra)
               if f and (r := read_track(f, point, side, net, orange, tail))]
    confirmed = [r for r in results if r["player"] != "unknown"]
    away = elsewhere(frames, readings, point, side, net, orange) if readings is not None else None
    labels = {r["player"] for r in confirmed}
    if any(r["reason"] == "conflict" for r in results) or len(labels) > 1 or ("51" in labels and away):
        return dict(player="unknown", reason="conflict")
    if len(confirmed) == 2 and iou(confirmed[0]["box"], confirmed[1]["box"]) < .35:
        return dict(player="unknown", reason="conflict")
    if confirmed:
        answer = min(confirmed, key=lambda r: r["distance"])
        if away:
            answer["elsewhere"] = away
        return answer
    if away:
        return dict(player="other", reason="elsewhere", elsewhere=away)
    return results[0] if results else dict(player="unknown", reason="no_track")


def reverse(frames, stamp):
    """Reflect timestamps around impact without changing the source frames."""
    return [dict(f, t=round(2*stamp-f["t"], 6)) for f in reversed(frames)]


def before_jump(frames, extra, point, side, net, orange, landing):
    if (landing["review_player"] != "unknown" or landing["player"] != "unknown" or
            landing["reason"] not in ("no_track", "track")):
        return None
    t = point["time_s"]
    answer = check(reverse(frames, t), reverse(extra, t) if extra else None,
                   point, side, net, orange)
    if answer["player"] == "unknown" or identity(answer["votes"]) != answer["player"]:
        return None
    last = answer.pop("last_s")
    answer["first_s"] = round(2*t-last, 6)
    answer["time_s"] = round(2*t-answer["time_s"], 6)
    answer["before"] = answer.pop("after")
    answer["early_frames"] = answer.pop("late_frames")
    answer["foot_lift"] = answer.pop("foot_drop")
    answer["reason"] = "before_jump"
    return answer


def review_player(original, supported, new):
    """Keep a single-source 51 for inspection only. Never transfer it to a teammate."""
    if original == "51" and not supported:
        original = "unknown"
    if original == "unknown":
        return new
    if new == "unknown" or original == new:
        return original
    if {original, new} == {"57", "other"}:
        return "57"
    return "unknown"


def assess(frames, extra, point, side, net, orange, readings, tail, attack, original, supported):
    result = check(frames, extra, point, side, net, orange, readings, tail)
    if (attack and result["player"] == "unknown" and result["reason"] in ("no_track", "track")
            and original in ("unknown", "51") and not supported):
        linked = approach(frames, extra, point, side, net, orange, readings)
        if linked:
            result = linked
    result["review_player"] = review_player(original, supported, result["player"])
    if attack:
        early = before_jump(frames, extra, point, side, net, orange, result)
        if early:
            result["before_jump"] = early
            result["review_player"] = early["player"]
    return result


class LandingReview:
    """Optional sidecar for already linked actions. Keep the original result intact."""

    def __init__(self, limbs):
        self.limbs = limbs
        self.court = CourtReadings(limbs)

    def inspect(self, video, lock, item, row, side, net, orange, attack, retry_pose):
        previous = row["owner"]
        point = previous["point"]
        frames = self.limbs.scan(video, lock, item, point)
        extra = None
        if retry_pose is not None and "owner_initial" in row:
            extra = retry_pose.scan(video, lock, item, point, frames)
        readings = self.court.scan(video, lock, item, point, frames)
        limits = later_window(item, point, frames)
        tail = None
        if limits and any(next(paths(f, point, side, net), None) for f in (frames, extra) if f):
            tail = self.limbs.scan(video, lock, *limits)
        return assess(frames, extra, point, side, net, orange, readings, tail, attack,
                      previous["player"], row["supported_51"])
