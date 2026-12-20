#!/usr/bin/env python3
"""Cache label-free motion and ball features for a local review window."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np

from detect_broadcast_replays import merge_intervals, purple_runs, replay_pairs
from extract_rally_state_motion_features import OFFSETS as MOTION_OFFSETS
from extract_rally_state_motion_features import motion_features_from_frames, motion_frame


def review_times(start_s: float, end_s: float) -> np.ndarray:
    if not (0 <= start_s <= end_s - 5 and math.isfinite(end_s)):
        raise ValueError("review window must span at least five seconds")
    return start_s + 3 + np.arange(math.floor(end_s - start_s - 5 + 1e-6) + 1)


def replay_intervals(video: str, start_s: float, end_s: float) -> np.ndarray:
    runs, duration = purple_runs(video, start_s=start_s, end_s=end_s)
    if duration < end_s - start_s - .5:
        raise RuntimeError("replay scan ended before the requested clip")
    intervals = merge_intervals([
        {"start_s": row["start_s"], "end_s": row["end_s"], "reasons": []}
        for row in runs + replay_pairs(runs, max_duration_s=60)
    ])
    return np.asarray([[row["start_s"] + start_s, min(end_s, row["end_s"] + start_s)]
                       for row in intervals], dtype=float).reshape(-1, 2)


def sampled_frames(video: str, start_s: float, ticks: list[int]):
    """Seek once, then decode in order. A tick is half a second from clip start."""
    capture = cv2.VideoCapture(video)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps < 2:
            raise ValueError("expected readable video at 2 fps or higher")
        if start_s and not capture.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000):
            raise RuntimeError("could not seek to clip start")
        index = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
        for tick in ticks:
            timestamp = start_s + tick / 2
            target = int(timestamp * fps + .5)
            if target < index:
                raise RuntimeError(f"unexpected decoder position at {timestamp}s")
            while index < target:
                if not capture.grab():
                    raise RuntimeError(f"video ended before {timestamp}s")
                index += 1
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"could not decode frame at {timestamp}s")
            index += 1
            yield tick, frame
    finally:
        capture.release()


def extract(video: str, start_s: float, end_s: float, model, batch_size: int) -> dict:
    from extract_rally_ball_features import OFFSETS, normalized_detections, trajectory_features

    times = review_times(start_s, end_s)
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    # Integer ticks keep a shared frame identical across overlapping windows.
    centers = range(6, 6 + 2 * len(times), 2)
    motion_ticks = {t + 2 * offset for t in centers for offset in MOTION_OFFSETS}
    ball_offsets = [int(2 * offset) for offset in OFFSETS]
    ball_ticks = {t + offset for t in centers for offset in ball_offsets}
    motion, ball, batch = {}, {}, []
    last_ball_tick = max(ball_ticks)
    for tick, frame in sampled_frames(video, start_s, sorted(motion_ticks | ball_ticks)):
        if tick in motion_ticks:
            motion[tick] = motion_frame(frame)
        if tick not in ball_ticks:
            continue
        batch.append((tick, frame))
        if len(batch) < batch_size and tick != last_ball_tick:
            continue
        predictions = model.predict(
            [image for _, image in batch], imgsz=960, conf=.05, classes=[0],
            device="cpu", batch=len(batch), verbose=False,
        )
        for (key, image), prediction in zip(batch, predictions, strict=True):
            ball[key] = normalized_detections(prediction, image.shape[1], image.shape[0])
        batch.clear()
        if len(ball) % (10 * batch_size) == 0:
            print(f"ball frames={len(ball)}/{len(ball_ticks)}", flush=True)

    features = np.stack([
        np.concatenate((
            motion_features_from_frames([motion[t + 2 * offset] for offset in MOTION_OFFSETS]),
            trajectory_features([ball[t + offset] for offset in ball_offsets]),
        ))
        for t in centers
    ])
    if features.shape != (len(times), 89) or not np.isfinite(features).all():
        raise ValueError("invalid motion/ball features")
    return dict(video=video, start_s=start_s, end_s=end_s, times=times, features=features,
                replay_intervals=replay_intervals(video, start_s, end_s))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--start-s", type=float, required=True)
    parser.add_argument("--end-s", type=float, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.video.is_file() or not args.model.is_file() or args.model.suffix != ".pt":
        parser.error("provide a local video and an existing .pt ball detector")
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("choose a new .npz output path")
    start = time.perf_counter()
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    payload = extract(os.path.relpath(args.video), args.start_s, args.end_s,
                      YOLO(str(args.model.resolve())), args.batch_size)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as handle:
        np.savez_compressed(handle, **payload)
    print(json.dumps({"samples": len(payload["times"]), "dimensions": 89,
                      "replay_intervals": len(payload["replay_intervals"]),
                      "elapsed_s": round(time.perf_counter() - start, 3)}))


if __name__ == "__main__":
    main()
