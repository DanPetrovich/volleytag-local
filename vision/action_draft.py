#!/usr/bin/env python3
"""Prepare blind action-review batches and assemble a private draft for inspection."""

import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import quote

from export_personal_reel import command
import personal_rallies as pr
from visual_shortlist import proposals, sheets

PASS = ("perfect", "positive", "limited", "negative", "overpass", "error")
RESULTS = {
    "reception": PASS,
    "attack": ("kill", "positive", "covered", "defended", "in_play", "blocked", "error"),
    "serve": ("ace", "out_of_system", "in_play", "error"),
    "block": ("point", "touch", "blockout"),
    "defense": ("perfect", "positive", "in_play", "overpass", "error"),
    "set": ("perfect", "positive", "negative", "overpass", "error"),
    "freeball": PASS,
    "free_return": ("in_play", "error"),
    "cover": ("perfect", "in_play", "error"),
    "save": ("in_play", "error"),
    "other": (),
}
TEMPLATE = Path(__file__).resolve().parents[1] / "web/action-draft.html"
GUIDE = TEMPLATE.parents[1] / "docs/scouting.md"


def blind(queue):
    """Derive a single-video task without model scores, user decisions or prior labels."""
    if (queue.get("kind") != pr.KIND or queue.get("schema_version") != 1
            or queue.get("player") != 51 or queue.get("mode") != "experiment"
            or queue.get("frozen_tests_used") is not False or str(queue.get("set")) == "3"
            or queue.get("split") not in (None, "train", "calibration")):
        raise ValueError("expected an experimental development queue for player 51")
    rows = pr.manifest(queue["items"], "experiment")["items"]
    video = rows[0]["video"]
    if any(row["video"] != video for row in rows):
        raise ValueError("use one recording per draft")
    cards = [dict(index=i, id=row["id"], start_s=row["window_start_s"], end_s=row["window_end_s"])
             for i, row in enumerate(rows, 1)]
    clips = dict(kind="volleytag.visual-review", schema_version=1, player=51,
                 frozen_tests_used=False, video=video, cards=cards)
    proposals(clips)  # Check the video, intervals and stable IDs against the original generator.
    return clips


def check_event(event, card):
    if not isinstance(event, dict):
        raise ValueError("expected an action")
    t, action, result = event.get("time_s"), event.get("action"), event.get("result")
    status, note = event.get("status"), event.get("note")
    if (type(t) not in (int, float) or not math.isfinite(t)
            or not card["start_s"] <= t < card["end_s"]):
        raise ValueError("action outside its rally")
    if (not isinstance(action, str) or action not in RESULTS
            or status not in ("likely", "check") or "result" not in event
            or (result is None and status != "check")
            or (result is not None and result not in RESULTS[action])):
        raise ValueError("invalid action, result or review status")
    if not isinstance(note, str) or not note.strip():
        raise ValueError("missing visual evidence")
    return dict(time_s=t, action=action, result=result, status=status, note=note.strip())


def assemble(queue, batches):
    """Require a decision even on empty cards. A saved player choice is not visual evidence."""
    clips = blind(queue)
    pending = {}
    for batch in batches:
        if not isinstance(batch, list):
            raise ValueError("each batch must be a JSON list")
        for record in batch:
            if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                raise ValueError("missing rally ID")
            if record["id"] in pending:
                raise ValueError("duplicate rally")
            pending[record["id"]] = record
    if set(pending) != {x["id"] for x in clips["cards"]}:
        raise ValueError("missing or unrelated rallies")
    items, counts = [], Counter()
    for card, row in zip(clips["cards"], queue["items"]):
        record = pending[card["id"]]
        if (type(record.get("index")) is not int or record["index"] != card["index"]
                or not isinstance(record.get("events"), list)):
            raise ValueError("stale index or missing events")
        events = [check_event(e, card) for e in record["events"]]
        if any(a["time_s"] >= b["time_s"] for a, b in zip(events, events[1:])):
            raise ValueError("duplicate or unordered contacts")
        selected = row["selected"]
        item = dict(card, selected=selected, events=events)
        decision = row.get("player_decision")
        if decision is not None:
            if (not isinstance(decision, dict) or decision.get("item_id") != card["id"]
                    or decision.get("include_in_reel") is not selected
                    or type(decision.get("count_as_touch")) is not bool
                    or (decision.get("successful_save") is not None
                        and type(decision["successful_save"]) is not bool)):
                raise ValueError("inconsistent player decision")
            item["player_decision"] = {key: decision.get(key) for key in
                                       ("count_as_touch", "successful_save", "contact_before_floor")}
            # A user decision about an occluded play must not create an AI grade.
            if decision.get("contact_before_floor") == "unknown":
                if len(events) > 1:
                    raise ValueError("ambiguous player decision on a multi-action rally")
                item["events"] = events = []
        for event in events:
            # A reel may include a non-contact. Never publish a contrary result as likely.
            if not selected or (decision and not decision["count_as_touch"]):
                event["status"] = "check"
            save = decision.get("successful_save") if decision else None
            if (save is not None and event["action"] == "defense"
                    and save != (event["result"] in ("perfect", "positive", "in_play"))):
                event["status"] = "check"
        item["review"] = ((decision is None and selected != bool(events))
                          or any(e["status"] == "check" for e in events))
        for event in events:
            if event["status"] == "likely":
                counts[(event["action"], event["result"])] += 1
        items.append(item)
    summary = dict(rallies=len(items), selected=sum(x["selected"] for x in items),
                   review=sum(x["review"] for x in items), graded=sum(counts.values()),
                   proposed=sum(len(x["events"]) for x in items),
                   by_result=[dict(action=a, result=r, count=n) for (a, r), n in sorted(counts.items())])
    return dict(kind="volleytag.action-draft", schema_version=1, player=51, video=clips["video"],
                confirmed=False, summary=summary, items=items)


def write(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def prepare(queue, work, batch_size, render=False):
    pr.local(work)
    if batch_size < 1:
        raise ValueError("expected a positive batch size")
    clips = blind(queue)
    work.mkdir(parents=True, exist_ok=False)
    write(work / "clips.json", clips)
    (work / "scouting.md").write_text(GUIDE.read_text(encoding="utf-8"), encoding="utf-8")
    if render:
        sheets(clips, work / "sheets")
    cards = clips["cards"]
    for start in range(0, len(cards), batch_size):
        batch = work / f"part-{start // batch_size + 1:03}"
        batch.mkdir()
        write(batch / "clips.json", dict(clips, cards=cards[start:start + batch_size]))


def review_windows(data):
    """Keep enough context around disputed actions. Show missed rallies in full."""
    windows = []
    for row in data["items"]:
        if not row["review"]:
            continue
        times = [e["time_s"] for e in row["events"] if e["status"] == "check"]
        left, right = row["start_s"], row["end_s"]
        if times:
            left, right = max(left, min(times) - 3), min(right, max(times) + 4.5)
        windows.append(pr.item(data["video"], left, right, index=row["index"]))
    return windows


def report(queue, work, output, set_number, review_reel=False):
    pr.local(work)
    pr.local(output)
    if set_number not in (1, 2, 4, 5) or str(queue.get("set", set_number)) != str(set_number):
        raise ValueError("expected matching development set")
    if output.exists():
        raise FileExistsError(output)
    clips = blind(queue)
    if pr.read(work / "clips.json") != clips:
        raise ValueError("the review belongs to another queue")
    batches = []
    offset = 0
    for path in sorted(work.glob("part-*/clips.json")):
        result = path.with_name("events.json")
        if not result.is_file():
            raise ValueError(f"unfinished review: {result}")
        batch, answers = pr.read(path), pr.read(result)
        cards = batch.get("cards")
        if (not isinstance(cards, list) or not cards
                or batch != dict(clips, cards=clips["cards"][offset:offset + len(cards)])):
            raise ValueError(f"stale batch: {path}")
        offset += len(cards)
        if (not isinstance(answers, list) or not all(isinstance(a, dict) and isinstance(a.get("id"), str)
                                                    for a in answers)
                or {r["id"] for r in batch["cards"]} != {a.get("id") for a in answers}):
            raise ValueError(f"mismatched batch: {result}")
        batches.append(answers)
    data = assemble(queue, batches)
    data["set"] = set_number
    windows = review_windows(data) if review_reel else []
    if windows:
        elapsed = 0
        for window in windows:
            data["items"][window["index"] - 1]["review_offset_s"] = round(elapsed, 3)
            elapsed += window["window_end_s"] - window["window_start_s"]
    video = quote(os.path.relpath(data["video"], pr.local(output)), safe="/")
    payload = json.dumps(dict(data, video=video), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    # Keep exported HTML self-contained, including the same labels as the live tagger.
    scouting = TEMPLATE.with_name("scouting.js").read_text(encoding="utf-8")
    html = TEMPLATE.read_text(encoding="utf-8").replace(
        '<script src="scouting.js"></script>', f"<script>{scouting}</script>"
    ).replace("__VOLLEYTAG_DRAFT__", payload)
    if windows:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as folder:
            temp = Path(folder) / "review.mp4"
            subprocess.run(command(windows, temp), check=True)
            output.mkdir()
            temp.rename(output / "review.mp4")
    else:
        output.mkdir(parents=True, exist_ok=False)
    write(output / "draft.json", data)
    with (output / "draft.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["set", "player", "rally", "seconds", "action", "result", "status", "source"])
        for row in data["items"]:
            for e in row["events"]:
                writer.writerow([set_number, 51, row["index"], e["time_s"], e["action"], e["result"],
                                 e["status"], "ai_draft"])
    with (output / "index.html").open("x", encoding="utf-8") as handle:
        handle.write(html)
    return data["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    start, finish = sub.add_parser("prepare"), sub.add_parser("report")
    for cmd in (start, finish):
        cmd.add_argument("queue", type=Path)
        cmd.add_argument("--work", type=Path, required=True)
    start.add_argument("--batch-size", type=int, default=12)
    start.add_argument("--sheets", action="store_true", help="render new local contact sheets")
    finish.add_argument("--output", type=Path, required=True)
    finish.add_argument("--set", type=int, required=True, choices=(1, 2, 4, 5))
    finish.add_argument("--review-reel", action="store_true", help="export uncertain moments with FFmpeg")
    args = parser.parse_args()
    pr.local(args.queue, ".json")
    queue = pr.read(args.queue)
    if args.action == "prepare":
        prepare(queue, args.work, args.batch_size, args.sheets)
        print("Review each part-*/clips.json and save part-*/events.json in", args.work)
    else:
        print(report(queue, args.work, args.output, args.set, args.review_reel))
        print(args.output / "index.html")


if __name__ == "__main__":
    main()
