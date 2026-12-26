"""Private, read-only referee and scoreboard checks on a locked night forecast."""

import argparse
import os
from pathlib import Path

from action_audit import predict
from night_tracking import signature
from paired_review import digest, encode, local, read, save_once, snapshot
from referee_followup import followup
from referee_pose import Observations, crop
from referee_score import changes, observe
from referee_signal import active_end, contextual, gestures


def agreement(row):
    """Return the paired score delta, never a personal attribution."""
    a, b = row["a"], row["b"]
    if not a or not b or any(a[k] != b[k] for k in ("before", "after")):
        return None
    if any(not isinstance(a[k], list) or len(a[k]) != 2 or
           not all(type(v) is int and v >= 0 for v in a[k]) for k in ("before", "after")):
        return None
    delta = [y-x for x, y in zip(a["before"], a["after"])]
    if sorted(delta) != [0, 1]:
        return None
    return "team" if delta[0] else "opponent"


def openings(rows):
    """Missing lead-in, including a possible administrative point or a truncated recording."""
    for i, row in enumerate(rows):
        if i and rows[i-1]["set"] == row["set"]:
            continue
        scores = [row[key]["before"] for key in ("a", "b") if row[key]]
        if not any(any(s) for s in scores):
            continue
        lo = max(rows[i-1]["end"] if i else 0, row["start"]-45)
        yield dict(id=row["id"], set=row["set"], start=max(0, min(lo, row["start"])),
                   end=row["start"], scores=scores, review=True)


def spans(rows, selected, gaps):
    """Include the entire blind end search even if the night estimate was too early."""
    windows = [(g["start"], g["end"]) for g in gaps if g["start"] < g["end"]]
    for i, row in enumerate(rows):
        if row["id"] in selected:
            stop = min(row["start"]+41, rows[i+1]["start"]) if i+1 < len(rows) else row["end"]+8
            windows.append((max(0, row["start"]-9), max(row["end"]+8, stop)))
    merged = []
    for lo, hi in sorted(windows):
        left, right = int(lo), int(hi)+1
        if merged and left <= merged[-1][1]+2:
            merged[-1][1] = max(right, merged[-1][1])
        else:
            merged.append([left, right])
    for lo, hi in merged:
        for start in range(lo, hi, 66):
            yield start, min(hi, start+66)


def exclusions(video, lock, lo, hi, folder, only=False):
    from detect_broadcast_replays import purple_runs, replay_pairs
    token = signature([digest(Path(__file__).with_name("detect_broadcast_replays.py")), .16, 60,
                       lock, lo, hi])
    path = folder/f"bumper-{token}.json"
    if path.is_symlink():
        raise ValueError("unexpected bumper cache link")
    if not path.exists():
        if only:
            raise ValueError("missing broadcast masks")
        runs, _ = purple_runs(str(video), threshold=.16, start_s=lo, end_s=hi)
        blocks = [(round(lo+x["start_s"], 3), round(lo+x["end_s"], 3))
                  for x in runs+replay_pairs(runs, 60)]
        save_once(path, encode(dict(rows=blocks, lock=signature([token, blocks]))))
    packet = read(path)
    if signature([token, packet["rows"]]) != packet["lock"]:
        raise ValueError("changed broadcast masks")
    return packet["rows"]


def opening_review(gap, signals, updates, blocked):
    lo, hi = gap["start"], gap["end"]
    # Preserve the full interval even when there is no evidence for a new rally.
    returns = sorted({b for a, b in blocked if lo < b < hi})
    candidates = []
    for event in signals:
        t = event["t"]
        if not lo <= t < hi-8:
            continue
        start = max([max(lo, t-8)] + [s for s in returns if s < t])
        end = min([hi, t+3] + [a for a, b in blocked if a > t])
        candidates.append(dict(signal=event, start=start, end=end))
    # Highlight the first signal in the existing preview window after returning to court.
    # A bumper is not proof of play. Retain all other candidates, including the empty case.
    after_return = next((i for i, c in enumerate(candidates) if c["start"] in returns), None)
    return dict(gap, status="inspect" if hi > lo else "no_video", returns=returns,
                after_return=after_return,
                candidates=candidates, changes=[x for x in updates if lo <= x["t"] < hi])


def assess(row, events, typed, updates, team_row, next_start=None):
    """A changed graphic supports a team outcome. Never upgrade a touch or award an ace."""
    end = row["end"]
    score = agreement(row)
    recent = [u for u in updates if end-.4 <= u["t"] <= end+7
              and (next_start is None or u["t"] < next_start)]
    changed = None
    if len(recent) == 1 and team_row:
        changed = "team" if recent[0]["row"] == team_row else "opponent"
    state = "unknown"
    if score and changed:
        state = "consistent" if score == changed else "conflict"
    elif len(recent) > 1:
        state = "multiple_changes"
    return dict(id=row["id"], set=row["set"], start=row["start"], end=end,
                gestures=typed, from_start=active_end(events, row["start"], next_start),
                readings=score, changes=recent, graphic=changed, status=state,
                winner=score if state == "consistent" else None)


def run(folder, output, cache, box, team_row=None, rallies=None, device="cpu", only=False,
        *, court=False, wall=None, wall_team=None, wall_font=None):
    local(output)
    local(cache)
    crop(box)
    if team_row not in (None, "top", "bottom") or output.exists():
        raise ValueError("invalid row or output already exists")
    data, lock = snapshot(folder)
    video = Path(data["video"])
    rows = data["rows"]
    ids = {x["id"] for x in predict(rows)}
    selected = set(rallies) if rallies is not None else ids
    if not selected <= ids:
        raise ValueError("unknown rally")
    gaps = list(openings(rows))
    if (wall is None) != (wall_font is None):
        raise ValueError("use --wall and --wall-font together")
    if wall_team and wall is None:
        raise ValueError("wall sides require wall fields")
    if court or wall is not None:
        from court_review import audit, side_map
        from court_view import observe as court_frames, regions
        from wall_calibration import load
        regions(wall)
        atlas, calibration = load(wall_font) if wall is not None else (None, None)
        sides = side_map(wall_team)
        if sides.keys() - {row["set"] for row in rows}:
            raise ValueError("unknown set for wall side")
        observed, scanned = [], []
    detector = Observations(cache, device, only)
    frames, digits, blocked = [], [], []
    video_lock = data["video_sha256"]
    intervals = list(spans(rows, selected, gaps))
    limit = None
    if intervals:
        from detect_nonmatch_intervals import duration_seconds
        limit = duration_seconds(video)
    for lo, hi in intervals:
        hi = min(limit, hi)
        if hi-lo < .4:
            continue
        frames.extend(detector.scan(video, video_lock, box, lo, hi))
        digits.extend(observe(video, video_lock, lo, hi, cache, only))
        blocked.extend(exclusions(video, video_lock, lo, hi, cache, only))
        if court or wall is not None:
            observed.extend(court_frames(video, video_lock, lo, hi, wall, cache, only))
            scanned.append((lo, hi))
    events = gestures(frames, blocked)
    updates = [u for u in changes(digits) if not any(a <= u["t"] <= b for a, b in blocked)]
    typed = contextual(events, rows)
    results = [assess(r, events, typed[i], updates, team_row,
                      rows[i+1]["start"] if i+1 < len(rows) else None)
               for i, r in enumerate(rows) if r["id"] in selected]
    following = {a["id"]: b["start"] for a, b in zip(rows, rows[1:])}
    for r in results:
        r["delayed"] = followup(digits, r, following.get(r["id"]), team_row, blocked)
    pending = [opening_review(g, events, updates, blocked) for g in gaps]
    if snapshot(folder)[1] != lock:
        raise ValueError("changed forecast")
    packet = dict(forecast=lock, pose=detector.version, box=box, team_row=team_row,
                  rows=results, openings=pending, signals=events, review_only=True)
    if court or wall is not None:
        from broadcast_check import check
        packet["court"] = audit(rows, results, pending, observed, wall, sides, blocked, events, updates, atlas)
        packet["court"]["calibration"] = calibration
        packet["continuity"] = check(rows, results, pending, packet["court"], observed, scanned, limit)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    save_once(output/"referee.json", encode(packet))
    return packet


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--box", nargs=4, type=float, required=True, metavar=("L", "T", "R", "B"))
    parser.add_argument("--team-row", choices=("top", "bottom"))
    parser.add_argument("--rallies", nargs="*", help="selected IDs or empty for openings only")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--cache", type=Path, default=Path("vision/runs/referee-cache"))
    parser.add_argument("--cached-only", action="store_true")
    parser.add_argument("--court", action="store_true", help="include diagnostic ball flights")
    parser.add_argument("--wall", type=int, nargs=8, metavar="XY",
                        help="left and right score L T R B fields at 1280x720, implies --court")
    parser.add_argument("--wall-font", type=Path, help="local calibration of whole score fields")
    parser.add_argument("--wall-team", action="append", metavar="SET=SIDE",
                        help="team field on the wall for a set, e.g. 1=left. Repeat per set")
    args = parser.parse_args()
    report = run(args.folder, args.output, args.cache, args.box, args.team_row, args.rallies,
                 args.device, args.cached_only, court=args.court, wall=args.wall, wall_team=args.wall_team,
                 wall_font=args.wall_font)
    print(args.output/"referee.json", len(report["rows"]), len(report["openings"]))


if __name__ == "__main__":
    main()
