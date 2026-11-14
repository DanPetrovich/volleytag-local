#!/usr/bin/env python3
"""Produce threshold/window diagnostics for a non-frozen STES transfer probe."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


CLASS_INDEXES = {"score": 1, "serve": 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("output", type=Path)
    return parser.parse_args()


def select_peaks(rows: list[list[float]], class_index: int, threshold: float,
                 nms_frames: int = 25) -> list[dict]:
    candidates = [
        {"frame": frame, "score": float(row[class_index])}
        for frame, row in enumerate(rows)
        if float(row[class_index]) >= threshold
    ]
    selected: list[dict] = []
    for candidate in sorted(candidates, key=lambda row: row["score"], reverse=True):
        if all(abs(candidate["frame"] - row["frame"]) > nms_frames
               for row in selected):
            selected.append(candidate)
    return selected


def match_events(truth: list[int], predictions: list[dict],
                 tolerance_frames: int) -> tuple[int, int, int]:
    unmatched = set(range(len(predictions)))
    matched = 0
    for frame in truth:
        eligible = [
            index for index in unmatched
            if abs(predictions[index]["frame"] - frame) <= tolerance_frames
        ]
        if eligible:
            best = min(eligible, key=lambda index: (
                abs(predictions[index]["frame"] - frame),
                -predictions[index]["score"],
            ))
            unmatched.remove(best)
            matched += 1
    return matched, len(predictions) - matched, len(truth) - matched


def main() -> None:
    args = parse_args()
    with gzip.open(args.scores, "rt", encoding="utf-8") as handle:
        scores = json.load(handle)
    truth_rows = json.loads(args.truth.read_text(encoding="utf-8"))
    truth = {row["video"]: row for row in truth_rows}
    thresholds = [0.25, 0.10, 0.05, 0.02, 0.01]
    tolerances = [3, 5, 10]
    matrix = []
    for threshold in thresholds:
        for tolerance_seconds in tolerances:
            tp = fp = fn = 0
            for video, rows in scores.items():
                for label, class_index in CLASS_INDEXES.items():
                    expected = [
                        event["frame"] for event in truth[video]["events"]
                        if event["label"] == label
                    ]
                    label_tp, label_fp, label_fn = match_events(
                        expected,
                        select_peaks(rows, class_index, threshold),
                        tolerance_seconds * 25,
                    )
                    tp += label_tp
                    fp += label_fp
                    fn += label_fn
            matrix.append({
                "threshold": threshold,
                "tolerance_seconds": tolerance_seconds,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "recall": tp / (tp + fn) if tp + fn else 0.0,
                "precision": tp / (tp + fp) if tp + fp else 0.0,
            })
    report = {
        "schema_version": 1,
        "kind": "volleytag.stes-transfer-score-diagnostic",
        "frozen_tests_used": False,
        "acceptance_criterion_changed": False,
        "source_maxima": {
            video: {
                label: max(float(row[class_index]) for row in rows)
                for label, class_index in CLASS_INDEXES.items()
            }
            for video, rows in sorted(scores.items())
        },
        "diagnostic_matrix": matrix,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
