"""Make a local, decision-only queue for personal points in the original audit."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
from urllib.parse import unquote

from paired_review import POINTS, WEB, encode, grade, number, read, save_once
from personal_rallies import local


def discrepancies(games):
    """Ask once per rally, even if the two reads place a point on different contacts."""
    groups = []
    for index, game in enumerate(games):
        items = game["checks"]["log"]["draft"]["items"]
        sides = {}
        for x in items:
            if x["rally"] is None:
                continue
            for side in ("ai", "human"):
                if x[side] and grade(x[side]) in POINTS:
                    sides.setdefault(x["rally"], {})[side] = x
        group = []
        for r in game["rows"]:
            key = r["id"]
            votes = sides.get(key, {})
            if len(votes) != 1:
                continue
            side, = votes
            event = votes[side][side]
            start, end = r["start"], r["end"]
            mark = game.get("notes", {}).get(key, [votes[side]["focus"]])[0]
            if not all(map(number, (start, end, mark))) or not 0 <= start < end:
                raise ValueError("Invalid point timing")
            group.append(dict(key=f"{index}-{key}", game=game["title"], rally=key, set=r["set"],
                              video=game["video"], start=start, end=end,
                              focus=max(start, min(mark, end)), action=event["action"]))
        groups.append(group)
    # Start with the longest series so comparison doesn't require switching games.
    return [item for group in sorted(groups, key=len, reverse=True) for item in group]


def build_points(games, folder):
    return build_queue(discrepancies(games), folder)


def build_queue(items, folder, *, reception=False):
    if not items:
        return None
    if len({item["key"] for item in items}) != len(items):
        raise ValueError("Duplicate replay key")
    local(folder)
    for item in items:
        video = unquote(item["video"])
        if not video.startswith("/vision/runs/") or local(Path(video[1:]), ".mp4") != video[1:]:
            raise ValueError("Expected a private match video")
    batch = sha256(encode(["reception", items] if reception else items).encode()).hexdigest()
    data = dict(batch=batch, items=items, reception=reception)
    state = dict(batch=batch, answers={}, revision=0)
    page = folder/("receptions.html" if reception else "points.html")
    answers = folder/("reception-answers.json" if reception else "point-answers.json")
    if page.exists() or answers.exists():
        raise FileExistsError("Use the existing review or a new audit directory")
    template = (WEB/"point-review.html").read_text(encoding="utf-8")
    save_once(answers, encode(state))
    save_once(page, template.replace("__QUEUE__", encode(data)))
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, help="directory with the private report.json")
    args = parser.parse_args()
    os.umask(0o077)
    local(args.audit/"report.json", ".json")
    print(build_points(read(args.audit/"report.json"), args.audit) or "No point discrepancies")
