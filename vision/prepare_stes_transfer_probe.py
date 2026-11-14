#!/usr/bin/env python3
"""Build a compact, non-frozen transfer probe for a VNL-STES checkpoint."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


OUTPUT_FPS = 25.0
CONTEXT_SECONDS = 5.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("transfer", type=Path)
    parser.add_argument("output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    transfer = json.loads(args.transfer.read_text())
    if transfer.get("frozen_tests_used") is not False:
        raise RuntimeError("transfer probe must not use frozen tests")
    args.output.mkdir(parents=True, exist_ok=True)
    frames_root = args.output / "frames"
    labels = []
    manifest = {"schema_version": 1, "frozen_tests_used": False, "clips": []}

    for video in transfer["videos"]:
        source_row = next(
            row for row in transfer["sources"] if row["video"] == video["video"])
        source = Path(source_row["source_video"])
        if not source.is_file():
            raise FileNotFoundError(source)
        source_fps = float(video["fps"])
        events = video["events"]
        start_seconds = max(
            0.0, float(events[0]["frame"]) / source_fps - CONTEXT_SECONDS)
        end_seconds = min(
            float(video["num_frames"]) / source_fps,
            float(events[-1]["frame"]) / source_fps + CONTEXT_SECONDS,
        )
        destination = frames_root / video["video"]
        destination.mkdir(parents=True, exist_ok=True)
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-ss", f"{start_seconds:.9f}", "-i", str(source),
            "-t", f"{end_seconds - start_seconds:.9f}",
            "-vf", f"fps={OUTPUT_FPS:g},scale=-2:224:flags=lanczos",
            "-q:v", "4", "-start_number", "0", str(destination / "%06d.jpg"),
        ]
        print("+", " ".join(command), flush=True)
        subprocess.run(command, check=True)
        frame_count = len(list(destination.glob("*.jpg")))
        if frame_count < 1:
            raise RuntimeError(f"no frames extracted for {video['video']}")
        rebased_events = []
        for event in events:
            event_seconds = float(event["frame"]) / source_fps
            frame = round((event_seconds - start_seconds) * OUTPUT_FPS)
            if not 0 <= frame < frame_count:
                raise RuntimeError(
                    f"rebased event outside clip: {video['video']} frame {frame}")
            rebased_events.append({
                "frame": frame,
                "label": event["label"],
                "comment": event.get("comment", ""),
            })
        labels.append({
            "video": video["video"],
            "num_frames": frame_count,
            "num_events": len(rebased_events),
            "events": rebased_events,
            "fps": OUTPUT_FPS,
            "width": 398,
            "height": 224,
        })
        manifest["clips"].append({
            "video": video["video"],
            "source": str(source),
            "start_seconds": start_seconds,
            "end_seconds": end_seconds,
            "frames": frame_count,
            "events": len(rebased_events),
        })

    (args.output / "challenge.json").write_text(
        json.dumps(labels, indent=2) + "\n")
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
