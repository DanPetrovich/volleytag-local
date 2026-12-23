"""Optional local search for missed receptions. Never modify a forecast or journal."""

import argparse
import os
from pathlib import Path
from urllib.parse import quote

from contact_evidence import atomic_json
from night_contact import save_report, source_data, tracker_cache
from night_sweep import Source
from night_tracking import load_track, signature
from paired_review import digest, encode, number, read
from personal_rallies import local
from point_review import build_queue
from serve_reception import load_ball_model, observe, propose, serving_team

WEIGHTS = Path("vision/models/ball-detector-v1-best.pt")


def schedule(rows):
    """Keep unknown servers eligible, including opening rallies and score gaps."""
    seen, previous = set(), None
    for r in rows:
        key = r["id"]
        if (key in seen or not number(r["start"]) or not number(r["end"])
                or not 0 <= r["start"] < r["end"]
                or previous and (r["set"] < previous["set"] or r["start"] <= previous["start"])):
            raise ValueError("invalid rally sequence")
        seen.add(key)
        row = {k: r.get(k) for k in ("id", "set", "start", "end", "before", "after")}
        for side in ("before", "after"):
            score = row[side]
            if not (isinstance(score, list) and len(score) == 2 and
                    all(type(x) is int and x >= 0 for x in score)):
                row[side] = None
        server = None
        if previous and previous["before"] and previous["after"]:
            server = serving_team(previous, row)
        yield row, server
        previous = row


def scan(reader, rows, tracks, cache, video_hash, *, cached_only=False):
    """The detector sees only video, tracks, rally boundaries and score changes."""
    if not rows or set(tracks) != {r["id"] for r in rows}:
        raise ValueError("incomplete tracks")
    code = signature([digest(Path(__file__).with_name(name)) for name in
                      ("serve_reception.py", "block_sweep.py")] + [digest(WEIGHTS)])
    if not cached_only:
        cache.mkdir(parents=True, exist_ok=True)
    model, results = None, []
    fps, offset = reader.fps, reader.offset
    for row, server in schedule(rows):
        track = tracks[row["id"]]
        hit = None
        if server != "own":
            key = signature([code, video_hash, fps, offset, row, track])
            path = cache/(key+".json")
            if not path.exists():
                if cached_only:
                    raise ValueError("missing reception cache")
                if model is None:
                    model = load_ball_model(WEIGHTS)
                samples = observe(reader.capture, fps, offset, row, track, model)
                atomic_json(path, dict(samples=samples, lock=signature([key, samples])))
            packet = read(path)
            samples = packet["samples"]
            if not samples or packet["lock"] != signature([key, samples]):
                raise ValueError("invalid reception cache")
            hit = propose(samples, track, offset, row, server)
        results.append(dict(row, server=server, proposal=hit))
    return dict(code=code, rows=results, fps=fps, offset=offset)


def additions(rows, views):
    """At most one reception per rally, even if another action occurs there."""
    if len(views) != len(rows) or set(views) != {r["id"] for r in rows}:
        raise ValueError("mismatched reception timeline")
    return [r["proposal"] for r in rows if r["proposal"] and
            not any(e["action"] == "reception" for view in views[r["id"]] for e in view)]


def cards(report, title, prefix=""):
    by_id = {r["id"]: r for r in report["rows"]}
    items = []
    for item in report["items"]:
        key = item["rally"]
        row = by_id[key]
        items.append(dict(key=prefix+key, rally=key, set=row["set"], game=title, action="reception",
                          video=report["video"], start=row["start"], focus=item["time_s"],
                          end=min(row["end"], item["time_s"]+.65)))
    return items


def run(folder, *, tracker=None, cached_only=False):
    src, video, video_hash, views = source_data(folder, False)
    cache = tracker_cache(folder, tracker)
    tracks = {r["id"]: load_track(cache, r) for r in src["rows"]}
    reader = Source(video)
    try:
        result = scan(reader, src["rows"], tracks, folder/"serve-cache", video_hash,
                      cached_only=cached_only)
    finally:
        reader.capture.release()
    if (src, video, video_hash, views) != source_data(folder, False):
        raise ValueError("inputs changed during scan")
    report = dict(result, schema=1, video="/"+quote(video.as_posix()), video_sha256=video_hash,
                  selection=src["lock"], tracker=cache.name, items=additions(result["rows"], views))
    path = folder/("receptions-"+signature(report)+".json")
    save_report(path, encode(report)+"\n")
    return path, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tracker")
    parser.add_argument("--cached-only", action="store_true")
    parser.add_argument("--review", type=Path, help="new directory for optional replays")
    args = parser.parse_args()
    os.umask(0o077)
    path, report = run(args.folder, tracker=args.tracker, cached_only=args.cached_only)
    print(path)
    print(len(report["rows"]), "rallies,", len(report["items"]), "additional replays")
    if args.review and report["items"]:
        local(args.review)
        args.review.mkdir(parents=True, exist_ok=False)
        print(build_queue(cards(report, "Приём подачи"), args.review, reception=True))


if __name__ == "__main__":
    main()
