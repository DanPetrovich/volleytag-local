"""Local review of opponent swings and three contacts after a proposed live-ball dig."""

import argparse
import os
from pathlib import Path

from action_audit import predict
from dig_continuation import recover
from dig_motion import scan as colour_scan
from night_dig import candidates
from night_tracker import profile_geometry
from paired_review import digest, encode, local, read, save_once, snapshot
from swing_chain import actor, analyze, suggestion, turns
from swing_detail import CROP, Detail, region
from swing_frames import Detector, HEIGHT, RATE, WIDTH, batches, interval


def geometry(profile, item):
    """A deciding set can change ends without changing the set number."""
    side, net, _ = profile_geometry(profile, WIDTH, HEIGHT, item["set"])
    side = profile.get("rally_sides", {}).get(item["rally"], side)
    if side not in ("near", "far"):
        raise ValueError("invalid rally side")
    return side, net


def isolated(frames, points, stamp, side, net, detail):
    """Localize an earlier arm motion even without a flight to the receiver.

    The other team may have blocked or played again. These hints are never
    inputs to the linked decision or the grade proposal.
    """
    other = "near" if side == "far" else "far"
    for point in points:
        if (point["time_s"] >= stamp-.24 or point["vy"] <= -.65
                or point["change"] < 1.05 or point["vx"]**2+point["vy"]**2 < .85**2):
            continue
        wide = actor(frames, point, other, net, True)
        close = actor(detail(point), point, other, net, True)
        if wide or close:
            yield dict(hit=point, wide=wide, close=close)


def review(video, lock, item, profile, detector, detail, independent=False, repair=False):
    side, net = geometry(profile, item)
    frames = detector.scan(video, lock, item)

    def close(point):
        return detail.scan(video, lock, item, point)

    stamp = item["time_s"]
    observed = analyze(frames, stamp, side, net, close)
    record = dict(item, side=side, evidence=observed, proposal=suggestion(item, observed),
                  frames=len(frames), frames_with_candidates=sum(bool(f["balls"]) for f in frames))
    if independent:
        points = turns([(f["t"], f["balls"]) for f in frames])
        record["isolated"] = list(isolated(frames, points, stamp, side, net, close))
    if repair:
        motion = [] if observed["sequence"] else colour_scan(detector, video, lock, item, frames)
        record["recovery"] = recover(frames, motion, stamp, side, net, close, observed)
    return record


def landmarks(evidence):
    """For inspection only. Neither arm decisions nor old grades go on the sheet."""
    before, after = evidence["possible_swings"], evidence["possible_sequences"]
    if len(before) == 1:
        yield "?", before[0]["hit"]
    if evidence["first"]:
        yield "1", evidence["first"]
    if len(after) == 1:
        yield "2", after[0]["second"]
        yield "3", after[0]["third"]


def sheet_marks(evidence, hints, recovery):
    marks = list(landmarks(evidence))
    if recovery:
        if recovery["point"]:
            label = "floor?" if recovery["status"] == "possible_floor" else "1?"
            marks.append((label, recovery["point"]))
        if recovery["opponent"]:
            marks.append(("?", recovery["opponent"]["hit"]))
        chain = recovery["sequence"]
        if chain and not any(label == "2" for label, _ in marks):
            marks.extend([("2?", chain["second"]), ("3?", chain["third"])])
    extra = [("?", h["hit"]) for h in hints if ("?", h["hit"]) not in marks]
    return sorted(extra+marks, key=lambda mark: mark[1]["time_s"])


def sheet(video, item, evidence, dest, hints=(), recovery=None):
    """Keep adjacent frames for a recovered turn. Never pad with a boundary frame."""
    marks = sheet_marks(evidence, hints, recovery)
    if len(marks) < 2 and not hints and not (recovery and recovery["point"]):
        return False
    import cv2
    import numpy as np
    start, end = interval(item)
    side = 204
    canvas = np.zeros((len(marks)*side, 7*side, 3), dtype=np.uint8)
    wanted = {}
    for row, (label, point) in enumerate(marks):
        anchor = round((point["time_s"]-start)*RATE-.5)
        stride = 1 if label in ("1?", "floor?") else 2
        for col in range(7):
            wanted.setdefault(anchor+stride*(col-3), []).append((row, col, label, point))
    index = 0
    for batch in batches(video, start, end):
        for frame in batch:
            for row, col, label, point in wanted.get(index, ()):
                x, y = region(point)
                patch = cv2.resize(frame[y:y+CROP, x:x+CROP], (side, side), interpolation=cv2.INTER_AREA)
                color = (90, 225, 255) if col == 3 else (255, 255, 255)
                if col == 3 and label in ("1?", "floor?"):
                    centre = (round((point["x"]-x)*side/CROP), round((point["y"]-y)*side/CROP))
                    cv2.circle(patch, centre, 19, color, 1, cv2.LINE_AA)
                line = f"{label}   {start+(index+.5)/RATE:.2f}"
                cv2.putText(patch, line, (5, 17), 0, .47, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(patch, line, (5, 17), 0, .47, color, 1, cv2.LINE_AA)
                canvas[row*side:(row+1)*side, col*side:(col+1)*side] = patch
            index += 1
    if abs(index-(end-start)*RATE) > 2:
        raise ValueError("incomplete swing sheet")
    ok, image = cv2.imencode(".jpg", canvas)
    if not ok:
        raise ValueError("cannot encode swing sheet")
    with dest.open("xb") as stream:
        stream.write(image.tobytes())
    return True


def run(folder, profile, output, cache, device="cpu", cached_only=False, sheets=False,
        independent=False, repair=False):
    local(output)
    local(cache)
    raw, lock = snapshot(folder)
    video, video_lock = Path(raw["video"]), raw["video_sha256"]
    items = list(candidates(dict(rows=predict(raw["rows"]))))
    for item in items:
        geometry(profile, item)
        if not item["start"] <= item["time_s"] <= item["end"]:
            raise ValueError("proposal outside rally")
    detector = Detector(cache, device, cached_only)
    detail = Detail(detector)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    if not cached_only:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    records = []
    for i, item in enumerate(items, 1):
        record = review(video, video_lock, item, profile, detector, detail, independent, repair)
        path = output/f"contact-{i:03}.jpg"
        if sheets and sheet(video, item, record["evidence"], path, record.get("isolated", ()),
                            record.get("recovery")):
            record["sheet"] = path.name
        records.append(record)
    if digest(video) != video_lock:
        raise ValueError("video changed during review")
    report = dict(forecast=lock, video_sha256=video_lock, profile=profile, device=device,
                  observations=detail.version, review_only=True, independent=independent, items=records)
    if repair:
        report["repair"] = True
    save_once(output/"swing.json", encode(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("vision/runs/swing-cache"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--cached-only", action="store_true")
    parser.add_argument("--sheets", action="store_true")
    parser.add_argument("--independent", action="store_true", help="also report unlinked swing hints")
    parser.add_argument("--repair", action="store_true", help="inspect obscured turns and team contacts")
    args = parser.parse_args()
    os.umask(0o077)
    local(args.profile, ".json")
    report = run(args.folder, read(args.profile), args.output, args.cache,
                 args.device, args.cached_only, args.sheets, args.independent, args.repair)
    print(args.output/"swing.json", len(report["items"]))


if __name__ == "__main__":
    main()
