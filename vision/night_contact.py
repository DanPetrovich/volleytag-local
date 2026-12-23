"""Generate optional, read-only timing and block evidence for a night review."""

import argparse
import base64
import hashlib
import math
import os
from pathlib import Path
import re
from statistics import median
from tempfile import NamedTemporaryFile

from contact_evidence import Extractor, estimate
from night_tracking import disputed, guided, load_track, original_views, plain_control, verified_source
from paired_review import WEB, encode, number, read
from participation import review_data


def proposal_groups(row, original, fps, legacy):
    """Same half-second grouping as the review reel. Never regroup after retiming."""
    parts, groups = [], []
    for view in row["readings"]:
        name = view["name"]
        if name in ("ИИ 1", "ИИ 2"):
            events = original[0 if name == "ИИ 1" else 1]
            if view["times"] != [e["time_s"] for e in events]:
                raise ValueError("reader clock mismatch")
            rate = 2
        else:
            events = [{} for _ in view["times"]]
            if name == "Повтор":
                rate = 3
            elif name == "Доп. просмотр" or name.startswith("По игроку"):
                rate = 4
            elif name.startswith("По мячу"):
                rate = 5
            else:
                raise ValueError("unknown reader")
        # Expected lag of an old post-fps stamp. Do not shift modern source timestamps.
        lag = .5/rate - .5/fps if legacy else 0
        for t, e in zip(view["times"], events, strict=True):
            if not number(t):
                raise ValueError("invalid contact clock")
            parts.append((t, name, lag, e.get("action") == "block"))
    for part in sorted(parts):
        if (not groups or part[0] - groups[-1][0][0] > .50
                or any(old[1] == part[1] for old in groups[-1])):
            groups.append([])
        groups[-1].append(part)
    for group in groups:
        yield dict(t=round(median(t for t, *_ in group), 4),
                   center=round(median(t+lag for t, _, lag, _ in group), 6),
                   block=any(block for *_, block in group), votes=[v[0] for v in group])


def proposals(rows, originals, cache, fps, legacy):
    items = []
    if len(originals) != len(rows) or set(originals) != {r["id"] for r in rows}:
        raise ValueError("rally mismatch")
    for row in rows:
        original = originals[row["id"]]
        if row["decision"] == "skip":
            if any(view["times"] for view in row["readings"]):
                raise ValueError("skipped proposal")
            continue
        track = load_track(cache, row)["samples"]
        for j, candidate in enumerate(proposal_groups(row, original, fps, legacy), 1):
            t = candidate["center"]
            samples = [dict(t=f["t"], box=f["box"]) for f in track if abs(f["t"]-t) <= .8]
            valid = [s for s in samples if s["box"]]
            box = min(valid, key=lambda s: abs(s["t"]-t))["box"] if valid else None
            items.append(dict(candidate, id=f'{row["id"]}-{j}', rally=row["id"], box=box, track=samples))
    return items


def timeline(rows):
    return [{k: row[k] for k in ("id", "start", "end", "set", "decision")} for row in rows]


def assess(reader, items, rows):
    index = {r["id"]: r for r in rows}
    if len(index) != len(rows) or len({x["id"] for x in items}) != len(items):
        raise ValueError("ambiguous identifiers")
    outputs = []
    for item in items:
        row = index[item["rally"]]
        center, box = item["center"], item["box"]
        in_play = row["start"] <= center <= row["end"]
        samples = reader.window(center, box, item["block"]) if box and in_play else []
        result = estimate(samples, center, box, item["block"], item["track"])
        if not in_play or not row["start"] <= result["time_s"] <= row["end"]:
            result = estimate([], center if in_play else item["t"], box, item["block"])
        outputs.append(dict(item, **result))
    return outputs


def block_review(items, rows, views, checks=()):
    """Keep every original marker. Add any distinct block from another video read."""
    by_rally = {row["id"]: [] for row in rows}
    for x in items:
        by_rally[x["rally"]].append(dict(x, block_review=x["block"]))
    result = []
    for row in rows:
        key = row["id"]
        markers = by_rally[key]
        original = views[key]
        sources = [original[2]] if len(original) > 2 else []
        sources.extend(batch[key]["events"] for batch in checks if key in batch)
        serial = 0
        for events in sources:
            # One reader's two touches must remain independently reviewable.
            taken = set()
            for event in events:
                if event["action"] != "block":
                    continue
                t = event["time_s"]
                if not number(t) or not row["start"]-1.6 <= t <= row["end"]+.9:
                    raise ValueError("invalid supplementary block time")
                near = min((m for m in markers if m["id"] not in taken),
                           key=lambda m: abs(m["t"]-t), default=None)
                if near is None or abs(near["t"]-t) > .5:
                    serial += 1
                    near = dict(id=f"{key}-b{serial}", rally=key, t=t, center=t, time_s=t,
                                block=False, refined=False, evidence=None, box=None, track=[],
                                votes=[], review_only=True)
                    markers.append(near)
                near["block_review"] = True
                near.setdefault("block_votes", []).append(t)
                taken.add(near["id"])
        result.extend(sorted(markers, key=lambda x: x["t"]))
    return result


def cached_checks(folder, cache, video, tracked, plain):
    """Use only the requested, already completed extra reads, never start a new one."""
    if not (tracked or plain):
        return []
    from night_worker import DEFAULT
    hints = read(folder.parent/"job.json").get("hints") or DEFAULT
    base = review_data(folder/"selection.html")
    pending = [row for row in base["rows"] if disputed(row)]
    return [fn(pending, video, hints, cache, cached_only=True)
            for fn, enabled in ((guided, tracked), (plain_control, plain)) if enabled]


def source_data(folder, touch):
    """Check the same locked schedule that tracking uses, including recovered rallies."""
    base, video, video_hash = verified_source(folder)
    views = original_views(folder, base)
    if not touch:
        return base, video, video_hash, views
    from night_touch import verify_changes
    report = review_data(folder/"touch.html")
    verify_changes(base, report)
    for before, after in zip(base["rows"], report["rows"], strict=True):
        prefix = before["readings"]
        extra = after["readings"][len(prefix):]
        if (after["readings"][:len(prefix)] != prefix or
                extra and [v["name"].split(" · ")[0] for v in extra] != ["По игроку", "По мячу"]):
            raise ValueError("unexpected reader changes")
    return report, video, video_hash, views


def tracker_cache(folder, name):
    choices = [p for p in (folder/"tracker").iterdir()
               if p.is_dir() and not p.is_symlink() and re.fullmatch("[a-f0-9]{64}", p.name)
               and (name is None or p.name == name)]
    if len(choices) != 1:
        raise ValueError("expected one existing tracker cache, specify --tracker HASH")
    return choices[0]


def save_report(path, text):
    """A second run may only publish identical files under the same name."""
    if path.exists():
        if path.is_symlink() or path.read_text(encoding="utf-8") != text:
            raise ValueError("existing report differs")
        return
    f = NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False)
    try:
        with f:
            f.write(text)
        os.link(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def strip(reader, item):
    """Five unmarked crops at adjacent source frames, independent of review answers."""
    import cv2
    cap = reader.capture
    w, h = int(cap.get(3)), int(cap.get(4))
    box = item["box"]
    side = min(w, h, max(360, round((box[3]-box[1])*2)) if box else w)
    if item["refined"] or item.get("sweep"):
        x, y = item["evidence"]["x"], item["evidence"]["y"]
    elif box:
        x, y = (box[0]+box[2])/2, box[1]+(box[3]-box[1])*.25
    else:
        x, y = w/2, h/2
    left = min(w-side, max(0, round(x-side/2)))
    top = min(h-side, max(0, round(y-side/2)))
    center = math.floor((item["time_s"]-reader.offset)*reader.fps + .5000001)
    first, end = max(0, center-2), min(int(cap.get(7)), center+3)
    if first >= end:
        return []
    if not cap.set(1, first) or abs(cap.get(1)-first) > .5:
        raise ValueError("cannot seek to preview")
    frames = []
    for i in range(first, end):
        ok, image = cap.read()
        if not ok:
            raise ValueError("preview decode failed")
        crop = image[top:top+side, left:left+side] if box else image
        thumb = cv2.resize(crop, (300, round(300*crop.shape[0]/crop.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError("preview encoding failed")
        frames.append([round(reader.offset+i/reader.fps, 6), base64.b64encode(buf).decode("ascii")])
    return frames


def page(reader, report):
    template = (WEB/"contact_view.html").read_text(encoding="utf-8")
    frames = {x["id"]: strip(reader, x) for x in report["items"]}
    return template.replace("__CONTACTS__", encode(dict(report, frames=frames)))


def run(folder, *, touch=False, legacy=False, tracker=None, tracked=False, plain=False):
    data = source_data(folder, touch)
    src, video, video_hash, views = data
    cache = tracker_cache(folder, tracker)
    checks = cached_checks(folder, cache, video, tracked, plain)
    reader = Extractor(video, Path("vision/models/ball-detector-v1-best.pt"),
                       Path("yolo11n-pose.pt"), folder/"contact-cache")
    try:
        items = proposals(src["rows"], views, cache, reader.fps, legacy)
        assessed = assess(reader, items, src["rows"])
        result = block_review(assessed, src["rows"], views, checks)
        report = dict(schema=1, video=src["video"], video_sha256=video_hash, fps=reader.fps,
                      offset=reader.offset, tracker=cache.name, selection=src["lock"],
                      touch=touch, legacy=legacy, tracked=tracked, plain=plain,
                      timeline=timeline(src["rows"]), items=result)
        html = page(reader, report)
    finally:
        reader.capture.release()
    if data != source_data(folder, touch):
        raise ValueError("changed review during processing")
    name = "contact-" + hashlib.sha256(html.encode("utf-8")).hexdigest()
    save_report(folder/(name+".json"), encode(report)+"\n")
    dest = folder/(name+".html")
    save_report(dest, html)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="completed night review with cached tracking")
    parser.add_argument("--tracker", help="tracker cache hash if multiple profiles were used")
    parser.add_argument("--touch", action="store_true", help="include additional touch-only views")
    parser.add_argument("--tracked", action="store_true", help="also review blocks from cached tracker reads")
    parser.add_argument("--plain", action="store_true", help="also review blocks from cached plain reads")
    parser.add_argument("--legacy-sheets", action="store_true", help="old post-fps stamps only")
    args = parser.parse_args()
    os.umask(0o077)
    print(run(args.folder, touch=args.touch, tracker=args.tracker, legacy=args.legacy_sheets,
              tracked=args.tracked, plain=args.plain))


if __name__ == "__main__":
    main()
