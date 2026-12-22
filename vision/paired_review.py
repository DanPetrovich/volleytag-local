#!/usr/bin/env python3
"""Lock two independent volleyball reads, then build a private review page."""

import argparse
from bisect import bisect_right
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from urllib.parse import quote

from action_draft import GUIDE, RESULTS
from personal_rallies import local, read

WEB = Path(__file__).resolve().parents[1] / "web"
POINTS = {("attack", "kill"), ("serve", "ace"), ("block", "point")}
KIND = "volleytag.paired-review"


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def grade(e):
    return e["action"], e["result"]


def validate(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty chronological rally list")
    prev = None
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError("expected a rally object")
        start, end, party = (row.get(k) for k in ("start", "end", "set"))
        if not (number(start) and number(end) and 0 <= start < end and
                type(party) is int and 1 <= party <= 5):
            raise ValueError(f"invalid interval at rally {i}")
        if prev and (prev["end"] > start or party < prev["set"]):
            raise ValueError(f"overlap or unordered set at rally {i}")
        prev = row
        for key in ("before", "after"):
            s = row.get(key)
            if not isinstance(s, list) or len(s) != 2 or any(type(n) is not int or n < 0 for n in s):
                raise ValueError(f"invalid scoreboard at rally {i}")
        delta = [a-b for a, b in zip(row["after"], row["before"])]
        winner = row.get("scorer")
        if (sorted(delta) != [0, 1] or winner not in ("unknown", "team", "opponent", "player", "error")
                or (winner != "unknown" and (winner == "opponent") != bool(delta[1]))):
            raise ValueError(f"score and winner conflict at rally {i}")
        if (not isinstance(row.get("events"), list) or type(row.get("review", False)) is not bool
                or not isinstance(row.get("note", ""), str)):
            raise ValueError(f"invalid rally record at {i}")
        last, points = -1, 0
        for e in row["events"]:
            if not isinstance(e, dict):
                raise ValueError("expected a contact object")
            t, a, r, status = (e.get(k) for k in ("time_s", "action", "result", "status"))
            if not (number(t) and t >= 0 and last < t and start - .4 <= t <= end + .4):
                raise ValueError(f"bad contact time at rally {i}")
            last = t
            if (not isinstance(a, str) or a not in RESULTS or "result" not in e
                    or status not in ("likely", "check")
                    or e.get("grade_status", "likely") not in ("likely", "check")
                    or (a == "other" and status != "check")
                    or not (r in RESULTS[a] or (r is None and (
                        status == "check" or e.get("grade_status") == "check")))
                    or not isinstance(e.get("note"), str) or not e["note"].strip()):
                raise ValueError(f"invalid grade or missing evidence at rally {i}")
            x, y = e.get("x"), e.get("y")
            if not ((x is None and y is None) or
                    (number(x) and number(y) and 0 <= x < 1920 and 0 <= y < 1080)):
                raise ValueError(f"invalid player location at rally {i}")
            points += grade(e) in POINTS
        if points > 1 or (points and (winner not in ("player", "unknown") or delta[1])) or (
                winner == "player" and not points):
            raise ValueError(f"personal point conflict at rally {i}")
    return rows


def align(left, right, tolerance, clock="time_s", delay=0):
    """Match one-to-one in order. Maximize count then minimize time distance. No use of labels."""
    @lru_cache(None)
    def solve(i, j):
        if i == len(left) or j == len(right):
            return 0, 0, ()
        choices = [solve(i+1, j), solve(i, j+1)]
        dt = round(abs(left[i][clock] - delay - right[j][clock]), 5)
        if dt <= tolerance and left[i].get("set") == right[j].get("set"):
            n, cost, pairs = solve(i+1, j+1)
            choices.append((n-1, round(cost+dt, 5), ((i, j),) + pairs))
        return min(choices)
    return solve(0, 0)[2]


def merged(left, right, pairs, clock="time_s"):
    """Keep both sides of a failed match visible. Preserve temporal order within gaps."""
    a = b = 0
    for i, j in (*pairs, (len(left), len(right))):
        gap = [(x, None) for x in left[a:i]] + [(None, y) for y in right[b:j]]
        yield from sorted(gap, key=lambda p: (p[0] or p[1])[clock])
        if i < len(left):
            yield left[i], right[j]
        a, b = i+1, j+1


def compare(left, right):
    rows = []
    matches = align(left, right, 3, "start")
    previous = {}
    for i, (a, b) in enumerate(merged(left, right, matches, "start"), 1):
        src = [r for r in (a, b) if r]
        flags = []
        if not a or not b or a["before"] != b["before"] or a["after"] != b["after"]:
            flags.append("boundary")
        for side, r in (("a", a), ("b", b)):
            if not r:
                continue
            prior = previous.get((side, r["set"]))
            if prior is not None and prior != r["before"] and "gap" not in flags:
                flags.append("gap")
            previous[side, r["set"]] = r["after"]
        if a and b and a["scorer"] != b["scorer"]:
            flags.append("winner")
        x, y = (r["events"] if r else [] for r in (a, b))
        pairs = align(x, y, 2)
        if len(pairs) != len(x) or len(pairs) != len(y) or any(
                x[u]["action"] != y[v]["action"] for u, v in pairs):
            flags.append("contact")
        if (any(grade(x[u]) != grade(y[v]) and x[u]["action"] == y[v]["action"] for u, v in pairs)
                or any(e.get("grade_status") == "check" for e in x+y)):
            flags.append("grade")
        if any(e["status"] == "check" for e in x+y) or any(r.get("review") for r in src):
            flags.append("check")
        slots = [dict(a=u, b=v) for u, v in merged(x, y, pairs)]
        rows.append(dict(id=f"r{i}", set=src[0]["set"], start=min(r["start"] for r in src),
                         end=max(r["end"] for r in src), flags=flags, a=a, b=b, slots=slots))
    return rows


def journal_slots(rows, journal):
    """Add an optional personal log after locking. Never change the blind queue flags."""
    if not isinstance(journal, list):
        raise ValueError("expected a list of journal entries")
    starts = [r["start"] for r in rows]
    if starts != sorted(starts):
        raise ValueError("ambiguous chronology")
    outside = []
    for r in rows:
        r["journal"] = []
    for e in journal:
        if (not isinstance(e, dict) or not number(e.get("time_s")) or e["time_s"] < 0
                or type(e.get("set")) is not int or not isinstance(e.get("action"), str)
                or e["action"] not in RESULTS or e.get("result") not in RESULTS[e["action"]]):
            raise ValueError("invalid journal event")
        entry = {k: e[k] for k in ("set", "time_s", "action", "result")}
        k = bisect_right(starts, e["time_s"]) - 1
        if k < 0 or rows[k]["set"] != e["set"] or e["time_s"] > rows[k]["end"] + 8:
            outside.append(entry)
        else:
            rows[k]["journal"].append(entry)
    for r in rows:
        log = sorted(r["journal"], key=lambda e: e["time_s"])
        r["journal"] = log
        slots = [dict(s, set=r["set"], time_s=(s["a"] or s["b"])["time_s"]) for s in r["slots"]]
        pairs = align(log, slots, math.inf, delay=1.68)
        r["slots"] = [dict(a=s and s["a"], b=s and s["b"], h=h)
                      for h, s in merged(log, slots, pairs)]
        r["different"] = [grade(e) for e in log] != [grade(e) for e in (r["a"] or {}).get("events", [])]
    return outside


def agreement(rows, side, outside=()):
    """Compare a locked read with assigned log entries, independently of other readers."""
    events, manual, pairs = [], [], []
    for r in rows:
        log = r["journal"]
        pred = (r[side] or {}).get("events", [])
        stamped = [dict(e, set=r["set"]) for e in pred]
        pairs.extend((log[i], pred[j]) for i, j in align(log, stamped, math.inf, delay=1.68))
        events.extend(stamped)
        manual.extend(log)
    return dict(events=len(events), marked=len(manual)+len(outside), pairs=len(pairs),
                strict=len(align(manual, events, 2)),
                same_type=sum(u["action"] == v["action"] for u, v in pairs),
                same_grade=sum(grade(u) == grade(v) for u, v in pairs),
                points=sum(grade(e) in POINTS for e in events),
                marked_points=sum(grade(e) in POINTS for e in (*manual, *outside)),
                same_points=sum(grade(u) in POINTS and grade(v) == grade(u) for u, v in pairs))


def summary(rows, outside=()):
    contacts = [r for r in rows if any(f in r["flags"] for f in ("contact", "check", "boundary", "gap"))]
    def group(rs):
        return dict(rallies=len(rs), seconds=round(sum(r["end"]-r["start"] for r in rs), 2))
    report = dict(visible=group(rows), contacts=group(contacts),
                  review=group([r for r in rows if r["flags"]]),
                  grades=group([r for r in rows if "grade" in r["flags"]]),
                  boundaries=group([r for r in rows if "boundary" in r["flags"]]),
                  gaps=group([r for r in rows if "gap" in r["flags"]]))
    recovered = [r for r in rows if r.get("recovered")]
    if recovered or any("score_gap" in r for r in rows):
        candidates = sum(bool(r["a"]["events"] or r["b"]["events"]) for r in recovered)
        report["recovery"] = dict(**group(recovered), candidates=candidates,
                                  partial=sum(r["partial"] for r in recovered))
    for side in ("a", "b", "union"):
        selected = [r for r in rows if any((r[s] or {}).get("events")
                                          for s in ("ab" if side == "union" else side))]
        report[side] = group(selected)
        if "journal" in rows[0]:
            report[side]["shared"] = sum(bool(r["journal"]) for r in selected)
    if "journal" in rows[0]:
        report["journal"] = group([r for r in rows if r["journal"]])
        report["unassigned"] = len(outside)
        report["agreement"] = {k: agreement(rows, k, outside) for k in ("a", "b")}
    return report


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).replace("<", r"\u003c")


def save_once(path, text):
    with path.open("x", encoding="utf-8") as f:
        f.write(text + "\n")


def prepare(video, folder, start, seconds):
    """Make one video-only packet, shared read-only by two isolated reviewers."""
    import cv2
    import numpy as np

    local(folder)
    source = local(video)
    cap = cv2.VideoCapture(source)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not number(fps) or fps < 2 or not number(start) or not number(seconds) or start < 0 or seconds <= 0:
            raise ValueError("invalid interval or unreadable video")
        end = min(start + seconds, cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps)
        if start >= end or not cap.set(cv2.CAP_PROP_POS_MSEC, start*1000):
            raise ValueError("interval outside video")
        folder.mkdir(parents=True, exist_ok=False)
        count, page, tiles = 0, 0, []

        def flush():
            nonlocal page
            while len(tiles) % 4:
                tiles.append(np.zeros_like(tiles[0]))
            grid = np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)])
            page += 1
            if not cv2.imwrite(str(folder/f"frames-{page:04}.jpg"), grid):
                raise OSError("could not write contact sheet")
            tiles.clear()

        while start + count/2 < end:
            if not cap.grab():
                if end - (start + count/2) < 1/fps:
                    break
                raise ValueError("incomplete video")
            t = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if t < start + count/2 - .5/fps:
                continue
            ok, frame = cap.retrieve()
            if not ok or abs(t - start - count/2) > .5:
                raise ValueError("missing or mistimed frame")
            tile = cv2.resize(frame, (448, round(448 * frame.shape[0]/frame.shape[1])), interpolation=cv2.INTER_AREA)
            for c, width in ((0, 3), (255, 1)):
                cv2.putText(tile, f"{t:.2f}", (3, 18), 0, .52, (c,)*3, width, cv2.LINE_AA)
            tiles.append(tile)
            count += 1
            if len(tiles) == 24:
                flush()
        if tiles:
            flush()
        if not count:
            raise ValueError("no samples")
    finally:
        cap.release()
    packet = dict(video=source, start=start, end=end, player=51, samples=count, sheets=page)
    save_once(folder/"interval.json", encode(packet))
    save_once(folder/"scouting.md", GUIDE.read_text(encoding="utf-8").rstrip())
    return packet


def freeze(video, left, right, dest):
    """The snapshot contains both independent forecasts and no personal log."""
    local(dest)
    source = local(video)
    if (video.suffix.lower() not in (".mp4", ".webm", ".mov") or
            any(c in source for c in r"\%?#") or not video.is_file()):
        raise ValueError("expected a private recording")
    paths = [local(p, ".json") for p in left+right]
    if len(set(paths)) != len(paths):
        raise ValueError("each part must be a distinct file")
    def joined(parts):
        seq = []
        for p in parts:
            seq.extend(validate(read(p)))
        return validate(seq)
    inputs = {path: digest(Path(path)) for path in paths}
    rows = compare(joined(left), joined(right))
    if any(digest(Path(path)) != checksum for path, checksum in inputs.items()):
        raise ValueError("a reader changed a file during the freeze")
    report = summary(rows)
    snapshot = dict(kind=KIND, schema_version=1, video=source, video_sha256=digest(video),
                    inputs=inputs, readers=[paths[:len(left)], paths[len(left):]], rows=rows, summary=report,
                    frozen_at=datetime.now(timezone.utc).isoformat())
    dest.mkdir(parents=True, exist_ok=False)
    save_once(dest/"forecast.json", encode(snapshot))
    save_once(dest/"forecast.sha256", digest(dest/"forecast.json"))
    return report


def snapshot(folder):
    local(folder)
    path = folder/"forecast.json"
    frozen = digest(path)
    if frozen != (folder/"forecast.sha256").read_text().strip():
        raise ValueError("the forecast has changed")
    data = read(path)
    if data["kind"] != KIND or data["schema_version"] != 1:
        raise ValueError("wrong forecast")
    video = Path(data["video"])
    if local(video) != data["video"] or digest(video) != data["video_sha256"]:
        raise ValueError("the recording has changed")
    for name, sig in data["inputs"].items():
        if local(Path(name), ".json") != name or digest(Path(name)) != sig:
            raise ValueError("an input has changed")
    return data, frozen


def apply_recovery(rows, checks):
    """Expand a fresh copy from snapshot. Preserve all original rally and slot IDs."""
    if not checks:
        return
    if checks.keys() - {r["id"] for r in rows if "gap" in r["flags"]}:
        raise ValueError("wrong score gap")
    expanded = []
    for r in rows:
        g = checks.get(r["id"])
        if g:
            if not expanded:
                raise ValueError("missing left anchor")
            prev = expanded[-1]
            if (g["id"] != r["id"] or g["set"] != r["set"] or prev["set"] != r["set"]
                    or (g["start"], g["end"]) != (prev["end"], r["start"])):
                raise ValueError("changed score gap")
            if g["status"] == "recovered":
                play = deepcopy(g["row"])
                if (play["id"] != prev["id"]+"a" or play["set"] != r["set"] or
                        not prev["end"] <= play["start"] < play["end"] <= r["start"] or
                        any(play[k]["before"] != prev[k]["after"] or
                            play[k]["after"] != r[k]["before"] for k in ("a", "b"))):
                    raise ValueError("inconsistent recovered rally")
                expanded.append(play)
                r["flags"].remove("gap")
            else:
                r["score_gap"] = {k:g[k] for k in ("start", "end", "status")}
        expanded.append(r)
    rows[:] = expanded


def add_replays(rows, replay):
    """Add separate suggestions after the two-reader comparison. Never assign a grade."""
    for r in rows:
        item = replay.get(r["id"])
        if not item:
            continue
        if r["slots"]:
            raise ValueError("review already has a contact")
        r["replay"] = item["note"]
        for e in item["events"]:
            proposal = dict(time_s=e["time_s"], action=e["action"], status=e["status"],
                            grade_status="check", result=None, note=item["note"])
            r["slots"].append(dict(a=None, b=None, zoom=proposal))


def render(folder, title, journal=None, replay=None, recovery=None):
    """Write a private page once. Keep any existing decisions tied to the exact data."""
    target = local(folder/"answers.json", ".json")
    data, frozen = snapshot(folder)
    rows = data["rows"]
    apply_recovery(rows, recovery)
    outside = []
    if replay:
        if journal:
            raise ValueError("keep the journal comparison separate from supplemental suggestions")
        add_replays(rows, replay)
    if journal:
        local(journal, ".json")
        outside = journal_slots(rows, read(journal))
    for row in rows:
        if not row["slots"]:
            row["slots"].append(dict(a=None, b=None))
        for n, s in enumerate(row["slots"], 1):
            s["id"] = f'{row["id"]}.{n}'
    result = summary(rows, outside)
    if replay:
        result["replay"] = dict(checked=len(replay), found=sum(bool(p["events"]) for p in replay.values()))
    result["unassigned"] = len(outside)
    lock = hashlib.sha256(encode([frozen, rows, outside]).encode()).hexdigest()
    view = dict(title=title, video="/" + quote(data["video"]), target=target,
                reel=(folder/"highlights.mp4").is_file(), extended=(folder/"extended.mp4").is_file(),
                lock=lock, rows=rows, outside=outside, summary=result)
    html = (WEB/"paired-review.html").read_text()
    for name in ("scouting.js", "paired-review.js"):
        html = html.replace(f'<script src="{name}"></script>',
                            "<script>\n" + (WEB/name).read_text() + "\n</script>")
    page = html.replace("__PAIRED_REVIEW__", encode(view))
    if (folder/"answers.json").exists():
        raise FileExistsError("do not replace an active review")
    save_once(folder/"index.html", page)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="cmd", required=True)
    batch = cmds.add_parser("prepare")
    batch.add_argument("video", type=Path)
    batch.add_argument("folder", type=Path)
    batch.add_argument("--start", type=float, default=0)
    batch.add_argument("--seconds", type=float, default=144)
    lock = cmds.add_parser("freeze")
    lock.add_argument("video", type=Path)
    lock.add_argument("folder", type=Path)
    for k in ("left", "right"):
        lock.add_argument("--"+k, type=Path, nargs="+", required=True)
    page = cmds.add_parser("render")
    page.add_argument("folder", type=Path)
    page.add_argument("--title", default="Сверка матча")
    page.add_argument("--journal", type=Path)
    args = parser.parse_args()
    if args.cmd == "prepare":
        report = prepare(args.video, args.folder, args.start, args.seconds)
    elif args.cmd == "freeze":
        report = freeze(args.video, args.left, args.right, args.folder)
    else:
        report = render(args.folder, args.title, args.journal)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
