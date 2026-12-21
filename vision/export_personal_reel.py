#!/usr/bin/env python3
"""Export confirmed gameplay or explicitly request a private experimental preview."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

from personal_rallies import KIND, YES, check_video, item, local, manifest, read, report, summary


def confirmed(queue):
    """Keep the original context around each point, in review order."""
    local(queue, ".json")
    stats = report(queue)
    if stats["pending"]:
        raise ValueError("complete the review before exporting")
    answers = read(queue.with_name(queue.stem + "-answers.json"))["answers"]
    items = [r for r in read(queue)["items"] if answers[r["id"]]["decision"] == YES]
    if not items:
        raise ValueError("no confirmed contacts")
    for video in {r["video"] for r in items}:
        check_video(video)
    return items


def preview(queue):
    """Keep proposals separate from answers. Never read or write an answers file here."""
    local(queue, ".json")
    data = read(queue)
    if (data.get("kind") != KIND or data.get("schema_version") != 1
            or data.get("mode") != "experiment" or data.get("player") != 51
            or data.get("frozen_tests_used") is not False):
        raise ValueError("expected a development forecast")
    rows = manifest(data["items"], "experiment")["items"]
    for row in rows:
        check_video(row["video"])
        if row["id"] != item(row["video"], row["window_start_s"], row["window_end_s"])["id"]:
            raise ValueError("stale proposal")
    items = [row for row in rows if row["selected"]]
    if not items:
        raise ValueError("no proposals selected")
    return items


def command(items, output):
    """Normalize portrait/landscape, frame rates and audio before concatenation."""
    local(output, ".mp4")
    if output.exists():
        raise FileExistsError(output)
    args = ["ffmpeg", "-nostdin", "-v", "error", "-n"]
    filters, streams = [], []
    for i, row in enumerate(items):
        start = row["window_start_s"]
        duration = row["window_end_s"] - start
        args.extend(["-threads", "2", "-ss", str(start), "-t", f"{duration:.6f}", "-i", row["video"]])
        filters.extend([
            f"[{i}:v:0]fps=30,scale=1920:1080:force_original_aspect_ratio=decrease,"
            f"pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,setpts=PTS-STARTPTS[v{i}]",
            f"[{i}:a:0]aresample=48000,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS[a{i}]",
        ])
        streams.append(f"[v{i}][a{i}]")
    filters.append("".join(streams) + f"concat=n={len(items)}:v=1:a=1[v][a]")
    return args + [
        "-filter_complex_threads", "2", "-filter_complex", ";".join(filters),
        "-map", "[v]", "-map", "[a]", "-map_metadata", "-1", "-map_chapters", "-1",
        "-c:v", "libx264", "-r", "30", "-fps_mode", "cfr", "-threads", "4", "-preset", "veryfast", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output),
    ]


def export(queue, output, additional=(), *, draft=False):
    select = preview if draft else confirmed
    items = [row for source in (queue, *additional) for row in select(source)]
    manifest(items, "audit")  # Check for duplicate or overlapping clips across reviews.
    local(output, ".mp4")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder) / "reel.mp4"
        subprocess.run(command(items, temp), check=True)
        os.link(temp, output)  # Atomic, and never replace an existing video.
    return summary(items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path)
    parser.add_argument("--also", type=Path, action="append", default=[], metavar="REVIEW",
                        help="append another queue of the same type in this order")
    parser.add_argument("--preview", action="store_true",
                        help="export selected proposals from experimental queues, ignoring all answers")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = export(args.queue, args.output, args.also, draft=args.preview)
    print("Unverified preview" if args.preview else "Confirmed", result, args.output)


if __name__ == "__main__":
    main()
