"""Private, read-only action audit for archived forecasts. No model or log is updated."""

import argparse
from bisect import bisect_right
from collections import Counter
import math
import os
from pathlib import Path
import re
from urllib.parse import quote

from paired_review import (POINTS, RESULTS, WEB, align, encode, grade, merged,
                           number, read, save_once, snapshot)
from personal_rallies import local
from point_review import build_points

LAG = 1.68  # Legacy journal timestamps follow the play (same convention as paired_review).
CONTINUED = {"defended", "covered", "positive"}


def event(e, source):
    t, a, g = e["time_s"], e["action"], e["result"]
    if (not number(t) or t < 0 or a not in RESULTS or
            not (g in RESULTS[a] or (source and g is None))):
        raise ValueError("invalid action or result")
    item = dict(time_s=t, action=a, result=g)
    if source:
        if e["status"] not in ("likely", "check") or e.get("grade_status", "likely") not in ("likely", "check"):
            raise ValueError("invalid confidence")
        item.update(source=source, note=e.get("note", ""), uncertain=e["status"] == "check",
                    pending=g is None or e.get("grade_status") == "check")
    return item


def streams(row):
    """Read proposals only. Neither journal slots nor answers determine the alignment."""
    for side in ("a", "b"):
        yield [event(e, side) for e in (row.get(side) or {}).get("events", [])]


def combine(row, paired):
    left, right = streams(row)
    if right and not paired:
        raise ValueError("unexpected second reader")
    groups = list(merged(left, right, align(left, right, 2)))
    zoom = [event(e, "zoom") for e in row.get("zoom", [])]
    if groups and zoom:
        raise ValueError("a supplemental replay needs an empty rally")
    groups += [(e, None) for e in zoom]
    out = []
    for a, b in groups:
        votes = [e for e in (a, b) if e]
        best = max(votes, key=lambda e: (e["action"] != "other", not e["uncertain"],
                                         e["result"] is not None, not e["pending"]))
        agree = bool(a and b and a["action"] == b["action"] != "other")
        reserve = best["uncertain"] and not agree
        split = paired and (not agree or grade(a) != grade(b))
        out.append(dict(best, votes=votes, reserve=reserve,
                        review=split or best["uncertain"] or best["pending"]))
    if any(not row["start"]-1.6 <= e["time_s"] <= row["end"]+.9 for e in left+right+zoom):
        raise ValueError("proposal outside its rally")
    return sorted(out, key=lambda e: e["time_s"])


def predict(rows, paired=True):
    """Freeze a single draft and its alternatives before bringing in any references."""
    out, seen = [], set()
    for r in rows:
        key = r["id"]
        if (not re.fullmatch(r"r[0-9]+[a-z]?", key) or key in seen or
                type(r["set"]) is not int or r["set"] < 1 or
                not number(r["start"]) or not number(r["end"]) or not 0 <= r["start"] < r["end"]
                or (out and (r["start"] <= out[-1]["start"] or r["set"] < out[-1]["set"]))):
            raise ValueError("invalid or duplicate rally")
        seen.add(key)
        src = r["a"] or r["b"]
        row = {k: r[k] for k in ("id", "set", "start", "end")}
        out.append(dict(row, before=src["before"], after=src["after"], proposals=combine(r, paired)))
    if not out:
        raise ValueError("no rally timeline")
    return out


def attach(rows, entries, lag=LAG):
    """Explicit rally IDs support reviewed archives. Preserve every late entry as such."""
    starts = [r["start"] for r in rows]
    by_id = {r["id"]: r for r in rows}
    out = {k: [] for k in by_id}
    outside = []
    for src in entries:
        x = event(src, None)
        if type(src["set"]) is not int or src["set"] < 1:
            raise ValueError("invalid set")
        i = bisect_right(starts, x["time_s"])-1
        if "rally" in src:
            r = by_id.get(src["rally"])
            if not r or r["set"] != src["set"] or not r["start"]-2 <= x["time_s"] <= r["end"]+20:
                raise ValueError("invalid archived assignment")
        elif i < 0 or rows[i]["set"] != src["set"] or x["time_s"] > rows[i]["end"]+8:
            outside.append(dict(x, set=src["set"]))
            continue
        else:
            r = rows[i]
        out[r["id"]].append(dict(x, late=x["time_s"] > r["end"]+8))
    return dict(by_id={k: sorted(v, key=lambda e: e["time_s"]) for k, v in out.items()},
                outside=outside, lag=lag)


def proposals(r, mode):
    if mode in ("a", "b"):
        return sorted([dict(v, review=v["uncertain"] or v["pending"])
                       for p in r["proposals"] for v in p["votes"] if v["source"] == mode],
                      key=lambda x: x["time_s"])
    if mode not in ("draft", "all"):
        raise ValueError("unknown mode")
    return [p for p in r["proposals"] if mode == "all" or not p["reserve"]]


def kind(h, p):
    if not h:
        return "extra"
    if not p:
        return "missing"
    if h["action"] != p["action"]:
        return "type"
    if p["result"] is None:
        return "unknown"
    if h["result"] == p["result"]:
        return "exact"
    if grade(h) == ("attack", "in_play") and p["result"] in CONTINUED:
        return "detail"
    return "grade"


def outcome(e):
    """Only for a descriptive breakdown of pairs, never for selecting a label."""
    action, result = grade(e)
    if result is None:
        return None
    if action == "attack":
        return "loss" if result in ("error", "blocked") else "kill" if result == "kill" else "continued"
    if action == "reception":
        return "good" if result in ("perfect", "positive") else "other"
    if action == "serve":
        return result if result in ("ace", "error") else "continued"
    if action == "defense":
        return result if result in ("overpass", "error") else "kept"
    return None


def compare(rows, ref, mode="draft", tolerance=math.inf):
    """Match within rallies by order and clock alone. Report the sensitive pairs."""
    items = []
    for r in rows:
        log, pred = ref["by_id"][r["id"]], proposals(r, mode)
        pairs = align(log, pred, tolerance, delay=ref["lag"])
        for n, (h, p) in enumerate(merged(log, pred, pairs), 1):
            delta = round(h["time_s"]-ref["lag"]-p["time_s"], 4) if h and p else None
            focus = p["time_s"] if p else min(r["end"], max(r["start"], h["time_s"]-ref["lag"]))
            basic = None
            if h and p and h["action"] == p["action"] and outcome(p) is not None:
                basic = outcome(h) == outcome(p)
            items.append(dict(rally=r["id"], set=r["set"], ordinal=n, focus=round(focus, 4), gap=not pred,
                              human=h, ai=p, kind=kind(h, p), delta=delta, basic=basic,
                              sensitive=bool(h and h["late"]) or (delta is not None and abs(delta) > 2)))
    for h in ref["outside"]:
        items.append(dict(rally=None, set=h["set"], ordinal=1, focus=h["time_s"],
                          human=h, ai=None, kind="outside", sensitive=True, gap=False, delta=None, basic=None))
    return items


def summarize(items):
    counts = Counter(x["kind"] for x in items)
    hits = {k: [x for x in items if x[k]] for k in ("human", "ai")}
    pairs = [x for x in items if x["ai"] and x["human"]]
    rallies = {k: {x["rally"] for x in xs if x["rally"]} for k, xs in hits.items()}
    points = {}
    for key, events in hits.items():
        ids = [x["rally"] for x in events if grade(x[key]) in POINTS and x["rally"]]
        if len(set(ids)) != len(ids):
            raise ValueError("conflicting point proposals in one rally")
        points[key] = set(ids)
    return dict(manual=len(hits["human"]), proposed=len(hits["ai"]), pairs=len(pairs),
                types=len(pairs)-counts["type"], exact=counts["exact"], detail=counts["detail"],
                missing=counts["missing"], outside=counts["outside"], extra=counts["extra"],
                manual_rallies=len(rallies["human"]), proposed_rallies=len(rallies["ai"]),
                shared_rallies=len(rallies["human"] & rallies["ai"]),
                sensitive=sum(x["sensitive"] for x in pairs),
                point_matches=len(points["human"] & points["ai"]),
                manual_points=sum(grade(x["human"]) in POINTS for x in hits["human"]),
                proposed_points=len(points["ai"]))


def evaluate(game, refs):
    modes = ["draft", "all", "a"] + (["b"] if game["paired"] else [])
    checks = {}
    for key, ref in refs.items():
        checks[key] = {}
        for mode in modes:
            items = compare(game["rows"], ref, mode)
            strict = compare(game["rows"], ref, mode, tolerance=2)
            checks[key][mode] = dict(summary=summarize(items), strict=summarize(strict), items=items)
    return dict(game, checks=checks)


def load_forecast(folder):
    """Night workflow: re-check the sealed paired forecast, including video and inputs."""
    raw, lock = snapshot(folder)
    return dict(video="/"+quote(raw["video"]), lock=lock, paired=True, rows=predict(raw["rows"]))


def build(games, dest):
    local(dest)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    template = (WEB/"action-audit.html").read_text(encoding="utf-8")
    page = template.replace("__SCOUTING__", (WEB/"scouting.js").read_text(encoding="utf-8"))
    data = encode(games)
    if build_points(games, dest):
        page = page.replace("<!--point-review-->", '<a href="points.html">Проверить очки</a>')
    save_once(dest/"report.json", data)
    save_once(dest/"index.html", page.replace("__GAMES__", data))
    return dest/"index.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory with the frozen paired forecast")
    parser.add_argument("journal", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", default="Матч")
    args = parser.parse_args()
    os.umask(0o077)
    game = load_forecast(args.folder)
    local(args.journal, ".json")
    ref = attach(game["rows"], read(args.journal))
    report = evaluate(dict(game, title=args.title), {"log": ref})
    print(build([report], args.output))


if __name__ == "__main__":
    main()
