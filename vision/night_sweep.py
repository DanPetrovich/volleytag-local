"""Search all rallies for possible blocks outside the existing contact replays."""

import argparse
import os
from pathlib import Path

from block_sweep import find_passes, observe, region
from contact_evidence import atomic_json, movie_clock
from night_contact import page, save_report, source_data, timeline, tracker_cache
from night_tracking import load_track, signature
from paired_review import digest, encode, number, read
from participation import review_data


def scan(reader, rows, tracks, geometry, cache, video_hash):
    """The search only receives source geometry, rally boundaries and tracking."""
    region(geometry)
    if not rows or len(rows) != len(tracks) or {r["id"] for r in rows} != set(tracks):
        raise ValueError("incomplete or duplicate rally list")
    cache.mkdir(parents=True, exist_ok=True)
    clock = [reader.fps, reader.offset]
    observations = []
    for r in rows:
        key = r["id"]
        track = tracks[key]
        if (reader.capture.get(3), reader.capture.get(4)) != (track["width"], track["height"]):
            raise ValueError("unexpected tracker dimensions")
        path = cache/(signature(["net-1", video_hash, clock, geometry, r])+".json")
        if not path.exists():
            samples = observe(reader.capture, *clock, geometry, r)
            atomic_json(path, dict(samples=samples, lock=signature([path.name, samples])))
        packet = read(path)
        samples = packet["samples"]
        if not samples or packet["lock"] != signature([path.name, samples]):
            raise ValueError("invalid net cache")
        events = find_passes(samples, geometry, track, reader.offset, r)
        observations.append(dict(r, passes=events))
    return observations


def outside_replays(observations, previous, tracks, offset):
    """A marker for another action does not guarantee that a block was reviewed."""
    schedule = {r["id"]: [] for r in observations}
    if len(schedule) != len(observations) or set(schedule) != set(tracks):
        raise ValueError("ambiguous sweep")
    for item in previous:
        if item.get("sweep"):
            raise ValueError("use the original contact report")
        if item["block"] or item.get("block_review"):
            if not number(item["time_s"]):
                raise ValueError("invalid old clock")
            schedule[item["rally"]].append(item["time_s"])
    additions = []
    for r in observations:
        key = r["id"]
        track = tracks[key]
        for n, event in enumerate(r["passes"], 1):
            t = event["t"]
            if not number(t) or not r["start"] <= t <= r["end"]:
                raise ValueError("net event outside play")
            if any(abs(old-t) <= 1.5000001 for old in schedule[key]):
                continue
            nearby = [s for s in track["samples"] if s["box"] and abs(s["t"]+offset-t) <= .4]
            nearest = min(nearby, key=lambda s: abs(s["t"]+offset-t), default=None)
            evidence = dict(x=event["x"]*track["width"]/640, y=event["y"]*track["height"]/360)
            additions.append(dict(id=f"{key}-n{n}", rally=key, t=t, time_s=t,
                                  block=False, block_review=True, refined=False,
                                  review_only=True, sweep=event, evidence=evidence,
                                  box=nearest["box"] if nearest else None))
    ids = {x["id"] for x in additions}
    if len(ids) != len(additions) or ids.intersection(x["id"] for x in previous):
        raise ValueError("duplicate marker")
    return additions


class Source:
    def __init__(self, video):
        import cv2
        self.fps, self.offset = movie_clock(video)
        self.capture = cv2.VideoCapture(str(video))
        if not self.capture.isOpened():
            raise ValueError("cannot open recording")


def original(report_path):
    """Only existing, paired contact exports can suppress a new replay."""
    html = report_path.with_suffix(".html")
    if (report_path.is_symlink() or not report_path.match("contact-*.json")
            or html.is_symlink() or not html.is_file() or report_path.stem != "contact-"+digest(html)):
        raise ValueError("expected an intact contact report")
    previous = review_data(html)
    previous.pop("frames")
    if read(report_path) != previous:
        raise ValueError("contact JSON differs from player")
    return previous


def run(report_path, geometry):
    folder = report_path.parent
    previous = original(report_path)
    src, video, video_hash, _ = source_data(folder, previous["touch"])
    if (previous["schema"] != 1 or previous["video_sha256"] != video_hash
            or previous["selection"] != src["lock"] or previous["video"] != src["video"]
            or previous["timeline"] != timeline(src["rows"])):
        raise ValueError("mismatched contact report")
    cache = tracker_cache(folder, previous["tracker"])
    rows = [{k: r[k] for k in ("id", "set", "start", "end")} for r in src["rows"]]
    tracks = {r["id"]: load_track(cache, r) for r in rows}
    reader = Source(video)
    try:
        if (reader.fps, reader.offset) != (previous["fps"], previous["offset"]):
            raise ValueError("changed source clock")
        hits = scan(reader, rows, tracks, geometry, folder/"net-cache", video_hash)
        additions = outside_replays(hits, previous["items"], tracks, reader.offset)
        report = dict(schema=1, video=src["video"], video_sha256=video_hash,
                      fps=reader.fps, offset=reader.offset, legacy=False, items=additions,
                      timeline=previous["timeline"], prior=signature(previous), geometry=geometry,
                      sweep_count=sum(len(r["passes"]) for r in hits))
        html = page(reader, report)
    finally:
        reader.capture.release()
    if previous != original(report_path) or src != source_data(folder, previous["touch"])[0]:
        raise ValueError("inputs changed during scan")
    name = "net-"+signature([report, html])
    save_report(folder/(name+".json"), encode(report)+"\n")
    dest = folder/(name+".html")
    save_report(dest, html)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="existing night_contact JSON")
    parser.add_argument("court", type=Path, help="JSON with tape and net lines on a 640 by 360 frame")
    args = parser.parse_args()
    os.umask(0o077)
    print(run(args.report, read(args.court)))


if __name__ == "__main__":
    main()
