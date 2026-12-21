#!/usr/bin/env python3
"""Pass unranked rally windows to a separate visual reader, then import its estimates."""

import argparse
import json
import math
from pathlib import Path
from urllib.parse import urlencode

import personal_rallies as pr


def prepare(hints):
    """Keep the original chronological proposals. Never include scores or answers."""
    if any(h.get("frozen_tests_used") or h.get("split") not in (None, "train", "calibration")
           or str(h.get("set")) == "3" for h in hints):
        raise ValueError("use only development recordings")
    data = pr.join_hints(hints)
    video = data["video"]
    pr.check_video(video)
    spans = pr.windows(data["candidates"], data["start_s"], data["end_s"])
    cards = [dict(index=i, id=pr.item(video, a, b)["id"], start_s=a, end_s=b)
             for i, (a, b) in enumerate(spans, 1)]
    if not cards:
        raise ValueError("no rally proposals")
    return dict(kind="volleytag.visual-review", schema_version=1, frozen_tests_used=False,
                video=video, player=51, cards=cards)


def proposals(clips):
    if (clips.get("kind") != "volleytag.visual-review" or clips.get("schema_version") != 1
            or clips.get("frozen_tests_used") is not False or clips.get("player") != 51):
        raise ValueError("expected a blind visual review")
    video = clips["video"]
    pr.check_video(video)
    rows = []
    for i, card in enumerate(clips["cards"], 1):
        row = pr.item(video, card["start_s"], card["end_s"])
        if card["index"] != i or card["id"] != row["id"]:
            raise ValueError("stale proposal")
        rows.append(row)
    return pr.manifest(rows, "experiment")["items"]


def build(clips, estimates, include_uncertain=False):
    """An estimate is never a human confirmation. Enforce an exact one-to-one join."""
    items = proposals(clips)
    if not isinstance(estimates, list) or len(estimates) != len(items):
        raise ValueError("expected one visual estimate per card")
    if any(not isinstance(e, dict) or not isinstance(e.get("id"), str) for e in estimates):
        raise ValueError("missing visual estimate ID")
    by_id = {e["id"]: e for e in estimates}
    if len(by_id) != len(estimates):
        raise ValueError("duplicate estimates")
    for i, row in enumerate(items, 1):
        a, b = row["window_start_s"], row["window_end_s"]
        if row["id"] not in by_id:
            raise ValueError("unmatched estimate")
        prediction = by_id[row["id"]]
        if prediction.get("index", i) != i:
            raise ValueError("stale estimate index")
        value = prediction.get("decision")
        if value not in ("yes", "no", "uncertain", "not_play"):
            raise ValueError("unknown visual estimate")
        t = prediction.get("time_s")
        if t is not None and (type(t) not in (int, float) or not math.isfinite(t)
                              or not a <= t < b or value not in ("yes", "uncertain")):
            raise ValueError("invalid contact time")
        row.update(visual_estimate=value, selected=value == "yes" or (include_uncertain and value == "uncertain"))
    return dict(pr.manifest(items, "experiment"), selection_source="visual_review",
                include_uncertain=include_uncertain)


def sheets(clips, output, rate=3):
    """Render a first pass for local visual inspection of constant-frame-rate video."""
    import cv2
    import numpy as np

    pr.local(output)
    rows = proposals(clips)
    capture = cv2.VideoCapture(clips["video"])
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not (1 <= rate <= 12 and rate <= fps < math.inf):
            raise ValueError("expected readable video and a sampling rate of 1–12 fps")
        output.mkdir(parents=True, exist_ok=False)
        count = 0
        for i, row in enumerate(rows, 1):
            start = math.ceil(row["window_start_s"] * fps)
            end = math.ceil(row["window_end_s"] * fps)
            if end <= start or not capture.set(cv2.CAP_PROP_POS_FRAMES, start):
                raise ValueError(f"cannot seek to card {i}")
            frames, sample = [], 0
            for frame in range(start, end):
                if not capture.grab():
                    raise ValueError(f"unexpected end of video in card {i}")
                if frame < start + round(sample * fps / rate):
                    continue
                ok, image = capture.retrieve()
                if not ok:
                    raise ValueError(f"cannot decode card {i}")
                tile = cv2.resize(image, (400, round(400 * image.shape[0] / image.shape[1])),
                                  interpolation=cv2.INTER_AREA)
                for color, thickness in ((0, 3), (255, 1)):
                    cv2.putText(tile, f"{i}  {frame / fps:.2f}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX,
                                .5, (color,) * 3, thickness, cv2.LINE_AA)
                frames.append(tile)
                sample += 1
                if len(frames) == 32 or start + round(sample * fps / rate) >= end:
                    while len(frames) % 4:
                        frames.append(np.zeros_like(tile))
                    page = np.vstack([np.hstack(frames[j:j + 4]) for j in range(0, len(frames), 4)])
                    if not cv2.imwrite(str(output / f"{i:03}-{(sample - 1) // 32 + 1:02}.jpg"), page):
                        raise OSError("failed to write contact sheet")
                    frames.clear()
                    count += 1
        return count
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    start = sub.add_parser("prepare")
    start.add_argument("hints", nargs="+", type=Path)
    render = sub.add_parser("sheets")
    render.add_argument("clips", type=Path)
    render.add_argument("--rate", type=int, default=3)
    finish = sub.add_parser("build")
    finish.add_argument("clips", type=Path)
    finish.add_argument("estimates", type=Path)
    finish.add_argument("--include-uncertain", action="store_true")
    for cmd in (start, render, finish):
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "sheets":
        print(sheets(pr.read(args.clips), args.output, args.rate), "local contact sheets")
        return
    path = pr.local(args.output, ".json")
    if (args.output.exists() or path.endswith("-answers.json")
            or args.output.with_name(args.output.stem + "-answers.json").exists()):
        parser.error("choose a new output without answers")
    if args.action == "prepare":
        data = prepare([pr.read(p) for p in args.hints])
    else:
        data = build(pr.read(args.clips), pr.read(args.estimates), args.include_uncertain)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    if args.action == "build":
        print(pr.summary([r for r in data["items"] if r["selected"]]))
        print("web/personal-rallies.html?" + urlencode(dict(queue=path, view="selected")))
    else:
        print(len(data["cards"]), "cards for visual review")


if __name__ == "__main__":
    main()
