"""Local review of opponent swings and three contacts after a proposed live-ball dig."""

import argparse
import os
from pathlib import Path

from action_audit import predict
from contact_landing import LandingReview
from contact_retry import Retry, retry
from dig_continuation import recover
from dig_motion import scan as colour_scan
from night_dig import candidates
from night_tracker import profile_geometry
from owner_review import OwnerReview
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


def supported_target(result):
    """Keep number-only guesses available for review without treating them as confirmed."""
    if result["player"] != "51":
        return False
    counts = result["votes"]
    return sum((counts["number51"] >= 1, counts["shoes"] >= 3, counts["detector"] >= 2)) >= 2


def review(video, lock, item, profile, detector, detail, independent=False, repair=False,
           owner=None, retry_pose=None, team_owners=False, landing=None):
    side, net = geometry(profile, item)
    frames = detector.scan(video, lock, item)

    def close(point):
        return detail.scan(video, lock, item, point)

    def assign(row, first):
        row["owner"] = first
        if (retry_pose is not None and first["reason"] in ("no_limb", "identity")
                and first["part"] != "foot"):
            point = first["point"]
            wide = owner.limbs.scan(video, lock, item, point)
            poses = retry_pose.scan(video, lock, item, point, wide)
            extra = retry(first, poses, point, side, net, profile["orange"])
            row["owner_initial"] = first
            if extra:
                row["owner"] = dict(extra, point=point, shifted=False, reason="retry_pose")
        row["supported_51"] = supported_target(row["owner"])

    stamp = item["time_s"]
    observed = analyze(frames, stamp, side, net, close)
    record = dict(item, side=side, evidence=observed, proposal=suggestion(item, observed),
                  frames=len(frames), frames_with_candidates=sum(bool(f["balls"]) for f in frames))
    if independent:
        points = turns([(f["t"], f["balls"]) for f in frames])
        record["isolated"] = list(isolated(frames, points, stamp, side, net, close))
    if repair or owner is not None:
        motion = [] if observed["sequence"] else colour_scan(detector, video, lock, item, frames)
        record["recovery"] = recover(frames, motion, stamp, side, net, close, observed)
        if owner is not None:
            first = owner.review(video, lock, item, profile, side, net, frames, motion,
                                 observed["first"], record["recovery"], close)
            assign(record, first)
            chain = observed["sequence"] or record["recovery"]["sequence"]
            if (team_owners or landing is not None) and chain:
                record["continuation"] = {}
                for position in ("second", "third"):
                    point = chain[position]
                    result = owner.inspect(video, lock, item, point, side, net, profile["orange"], close)
                    row = {}
                    assign(row, dict(result, point=point, shifted=False))
                    if landing is not None:
                        row["landing"] = landing.inspect(video, lock, item, row, side, net,
                                                         profile["orange"], position == "third",
                                                         retry_pose)
                    record["continuation"][position] = row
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


def sheet(video, item, evidence, dest, hints=(), recovery=None, owner=None, continuation=None):
    """Keep adjacent frames for a recovered turn. Never pad with a boundary frame."""
    marks = sheet_marks(evidence, hints, recovery)
    if continuation:
        marks = [(label, p) for label, p in marks if label.rstrip("?") not in ("2", "3")]
        marks.extend((label, continuation[key]["owner"]["point"])
                     for label, key in (("2?", "second"), ("3?", "third")))
        marks.sort(key=lambda mark: mark[1]["time_s"])
    point = owner.get("point") if owner else None
    if point and owner["shifted"]:
        marks.append(("1?", point))
        marks.sort(key=lambda mark: mark[1]["time_s"])
    if len(marks) < 2 and not hints and not (recovery and recovery["point"]) and not point:
        return False
    import cv2
    import numpy as np
    start, end = interval(item)
    side = 204
    canvas = np.zeros((len(marks)*side, 7*side, 3), dtype=np.uint8)
    wanted = {}
    for row, (label, point) in enumerate(marks):
        anchor = round((point["time_s"]-start)*RATE-.5)
        stride = 1 if label in ("1?", "floor?") or owner and label == "1" else 2
        for col in range(7):
            wanted.setdefault(anchor+stride*(col-3), []).append((row, col, label, point))
    index = 0
    for batch in batches(video, start, end):
        for frame in batch:
            for row, col, label, point in wanted.get(index, ()):
                x, y = region(point)
                patch = cv2.resize(frame[y:y+CROP, x:x+CROP], (side, side), interpolation=cv2.INTER_AREA)
                color = (90, 225, 255) if col == 3 else (255, 255, 255)
                if col == 3 and (label in ("1?", "floor?") or owner and label == "1"):
                    centre = (round((point["x"]-x)*side/CROP), round((point["y"]-y)*side/CROP))
                    cv2.circle(patch, centre, 19, color, 1, cv2.LINE_AA)
                line = f"{label}   {start+(index+.5)/RATE:.2f}"
                cv2.putText(patch, line, (5, 17), 0, .47, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(patch, line, (5, 17), 0, .47, color, 1, cv2.LINE_AA)
                guess = owner if label in ("1", "1?") else None
                check = None
                if continuation and label in ("2?", "3?"):
                    entry = continuation["second" if label == "2?" else "third"]
                    guess = entry["owner"]
                    check = entry.get("landing")
                if guess:
                    player = guess["player"]
                    note = "?" if player == "unknown" else f'{player}?  {guess["part"]}'
                    if player == "51" and not supported_target(guess):
                        note = "check number"
                    if check:
                        selected = check["review_player"]
                        note = {"51": "51?", "57": "57?", "other": "teammate?",
                                "unknown": "check player"}[selected]
                    cv2.putText(patch, note, (6, side-9), 0, .5, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(patch, note, (6, side-9), 0, .5, color, 1, cv2.LINE_AA)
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
        independent=False, repair=False, owner=False, offset_search=False, retry_pose=None,
        team_owners=False, landing=False):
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
    team_owners = team_owners or landing
    use_owner = owner or offset_search or retry_pose or team_owners
    inspector = OwnerReview(detector, offset_search) if use_owner else None
    extra = None
    if retry_pose is not None:
        local(retry_pose, ".pt")
        extra = Retry(inspector.limbs, retry_pose)
    landing_review = LandingReview(inspector.limbs) if landing else None
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    if not cached_only:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    records = []
    for i, item in enumerate(items, 1):
        record = review(video, video_lock, item, profile, detector, detail, independent, repair,
                        inspector, extra, team_owners, landing_review)
        path = output/f"contact-{i:03}.jpg"
        if sheets and sheet(video, item, record["evidence"], path, record.get("isolated", ()),
                            record.get("recovery"), record.get("owner"), record.get("continuation")):
            record["sheet"] = path.name
        records.append(record)
    if digest(video) != video_lock:
        raise ValueError("video changed during review")
    report = dict(forecast=lock, video_sha256=video_lock, profile=profile, device=device,
                  observations=detail.version, review_only=True, independent=independent, items=records)
    if repair or inspector is not None:
        report["repair"] = True
    if inspector is not None:
        report.update(owner=True, limb_version=inspector.limbs.version, offset_search=offset_search,
                      team_owners=team_owners)
    if extra is not None:
        report["retry_version"] = extra.extra.version
    if landing_review is not None:
        report["landing_version"] = landing_review.court.version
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
    parser.add_argument("--owner", action="store_true", help="also check player and limb at first contact")
    parser.add_argument("--team-owners", action="store_true", help="also check each linked follow-up")
    parser.add_argument("--landing", action="store_true", help="also follow the hitter after the turn")
    parser.add_argument("--retry-pose", type=Path, help="trusted local YOLO pose weights for missed limbs")
    parser.add_argument("--offset-search", action="store_true", help="also inspect nearby missed turns")
    args = parser.parse_args()
    os.umask(0o077)
    local(args.profile, ".json")
    report = run(args.folder, read(args.profile), args.output, args.cache,
                 args.device, args.cached_only, args.sheets, args.independent, args.repair,
                 args.owner, args.offset_search, args.retry_pose, args.team_owners, args.landing)
    print(args.output/"swing.json", len(report["items"]))


if __name__ == "__main__":
    main()
