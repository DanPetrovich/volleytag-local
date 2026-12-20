#!/usr/bin/env python3
"""Offline diagnostic: test whether a temporary loss of the player predicts a contact."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from contact_timing import QUEUE, propose, read_answers, read_json, report, uniform_control
from review_coverage import join_hints


def dip_scores(times, players):
    """Use confidence loss in either direction, upweighting sudden box changes."""
    if (times.ndim != 1 or players.shape != (times.size, 5) or not len(times)
            or not np.isfinite(times).all() or not np.isfinite(players).all()
            or np.any(np.diff(times) < .5) or (players < 0).any() or (players > 1).any()):
        raise ValueError("expected ordered half-second samples and normalized player detections")
    confidence = players[:, 0]
    nearby = np.zeros_like(confidence)
    for lag in range(1, min(len(times), 5)):
        valid = times[lag:] - times[:-lag] <= 2
        nearby[:-lag] = np.maximum(nearby[:-lag], confidence[lag:] * valid)
        nearby[lag:] = np.maximum(nearby[lag:], confidence[:-lag] * valid)
    distance = np.linalg.norm(np.diff(players[:, 1:3], axis=0), axis=1)
    jump = np.minimum(1, distance / np.maximum(players[1:, 4], .01))
    jump[np.diff(times) > .5] = 0
    return nearby * (1 - confidence) * (.75 + .25 * np.r_[0., jump])


def grid(clip, playback):
    data = join_hints([playback])
    start, end = clip["start_s"], clip["end_s"]
    if (clip["video"] != data["video"] or not data["start_s"] <= start < end <= data["end_s"]
            or not math.isfinite(end) or (end - start) % 1):
        raise ValueError("expected a matching playback file and a whole number of seconds")
    return np.array([start + tick / 2 for tick in range(4, int(2 * (end - start)) - 1)
                     if any(w["start_s"] <= start + tick / 2 <= w["end_s"] for w in data["windows"])])


def detect(video, start, times, model_path):
    from extract_review_features import sampled_frames

    if not model_path.is_file() or model_path.suffix != ".pt":
        raise ValueError("provide a local player detector checkpoint")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    ticks = [round(2 * (t - start)) for t in times]
    boxes = np.zeros((len(times), 5))
    batch = []
    pos = 0
    for tick, frame in sampled_frames(video, start, ticks):
        batch.append(frame)
        if tick != ticks[-1] and len(batch) < 12:
            continue
        results = model.predict(batch, imgsz=960, conf=.05, device="cpu",
                                batch=len(batch), verbose=False)
        for result in results:
            if len(result.boxes):
                j = int(result.boxes.conf.argmax())
                boxes[pos] = [float(result.boxes.conf[j]), *result.boxes.xywhn[j].tolist()]
            pos += 1
        batch.clear()
    if pos != len(times):
        raise ValueError("incomplete player detection pass")
    return boxes


def add_proposals(clip, playback, cache, model=None):
    """Read or create one private cache. Do not write to the original review queue."""
    times = grid(clip, playback)
    # There may be fewer positive ball detections than five peaks per minute.
    budget = len(clip["proposals"]["ball"])
    if (not len(times) or not budget or
            uniform_control(times.tolist(), budget) != clip["proposals"]["uniform"] or
            not set(clip["proposals"]["ball"]).issubset(times)):
        raise ValueError("need a positive budget and the original playback grid")
    if model is not None:
        with model.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if (str(data["video"].item()) != clip["video"] or
                    not np.array_equal(data["ts"], times) or
                    (model is not None and ("model_sha256" not in data or
                                            str(data["model_sha256"].item()) != digest))):
                raise ValueError("stale player cache")
            players = data["players"]
        scores = dip_scores(times, players)
    else:
        if model is None:
            raise ValueError("missing cache, provide --model for extraction")
        video = Path(clip["video"])
        if (video.is_absolute() or Path("vision/runs").resolve() not in video.resolve().parents
                or not video.is_file()):
            raise ValueError("expected a private development video under vision/runs/")
        players = detect(str(video), clip["start_s"], times, model)
        scores = dip_scores(times, players)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("xb") as handle:
            np.savez_compressed(handle, video=clip["video"], ts=times, players=players,
                                model=model.name, model_sha256=digest)
    selected = propose(dict(zip(times.tolist(), scores.tolist(), strict=True)),
                       playback["windows"], clip["end_s"] - clip["start_s"], max_peaks=budget)
    if len(selected["ball"]) != budget:
        raise ValueError("too few peaks for a matched-budget comparison")
    clip["proposals"]["player_dip"] = selected["ball"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path)
    parser.add_argument("--source", type=Path, action="append", nargs=2,
                        metavar=("PLAYBACK", "PLAYER_NPZ"), required=True)
    parser.add_argument("--model", type=Path, help="player detector for missing caches")
    parser.add_argument("--answers", type=Path)
    args = parser.parse_args()
    queue = read_json(args.queue)
    if (queue.get("kind") != QUEUE or queue.get("frozen_tests_used")
            or len(queue.get("clips", [])) != len(args.source)):
        parser.error("supply one playback and cache pair per development clip, in queue order")
    for clip, (path, cache) in zip(queue["clips"], args.source, strict=True):
        if cache.suffix != ".npz" or Path("vision/runs").resolve() not in cache.resolve().parents:
            parser.error("use private caches under vision/runs/")
        add_proposals(clip, read_json(path), cache, args.model)
    # Do not expose labels to extraction or peak selection.
    answers = read_answers(args.queue, args.answers) if args.answers else None
    print(json.dumps(report(queue, answers), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
