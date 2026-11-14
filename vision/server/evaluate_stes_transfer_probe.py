#!/usr/bin/env python3
"""Evaluate a VNL-STES checkpoint on non-frozen VolleyTag training sources."""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--criterion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    return parser.parse_args()


def patch_upstream(repository: Path) -> None:
    path = repository / "train_e2e_spatial.py"
    source = path.read_text(encoding="utf-8")
    wandb_import = "import wandb  # Add wandb import"
    if source.count(wandb_import) != 1:
        raise RuntimeError("unexpected upstream wandb import")
    source = source.replace(
        wandb_import,
        "class _DisabledWandb:\n"
        "    @staticmethod\n"
        "    def init(*args, **kwargs): return None\n"
        "    @staticmethod\n"
        "    def log(*args, **kwargs): return None\n"
        "wandb = _DisabledWandb()",
        1,
    )
    pretrained = "                    pretrained=is_rgb,"
    if source.count(pretrained) < 1:
        raise RuntimeError("unexpected upstream pretrained argument")
    source = source.replace(pretrained, "                    pretrained=False,", 1)
    path.write_text(source, encoding="utf-8")
    score_path = repository / "util" / "score.py"
    score_source = score_path.read_text(encoding="utf-8")
    matplotlib_import = "import matplotlib.pyplot as plt"
    if score_source.count(matplotlib_import) != 1:
        raise RuntimeError("unexpected upstream matplotlib import")
    score_path.write_text(
        score_source.replace(matplotlib_import, "plt = None", 1),
        encoding="utf-8",
    )


def select_peaks(scores: list[list[float]], class_index: int,
                 threshold: float, window: int) -> list[dict]:
    candidates = [
        {"frame": frame, "score": float(row[class_index])}
        for frame, row in enumerate(scores)
        if float(row[class_index]) >= threshold
    ]
    selected = []
    for candidate in sorted(candidates, key=lambda row: row["score"], reverse=True):
        if all(abs(candidate["frame"] - row["frame"]) > window
               for row in selected):
            selected.append(candidate)
    return sorted(selected, key=lambda row: row["frame"])


def match_events(truth: list[int], predictions: list[dict],
                 tolerance: int) -> tuple[int, int, int]:
    unmatched = set(range(len(predictions)))
    matched = 0
    for frame in truth:
        eligible = [index for index in unmatched
                    if abs(predictions[index]["frame"] - frame) <= tolerance]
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
    repository = args.repository.resolve()
    probe = args.probe.resolve()
    checkpoint = args.checkpoint.resolve()
    criterion_path = args.criterion.resolve()
    output = args.output.resolve()
    criterion = json.loads(criterion_path.read_text(encoding="utf-8"))
    if criterion.get("frozen_tests_used") is not False:
        raise RuntimeError("frozen tests are forbidden in the transfer probe")
    truth = json.loads((probe / "challenge.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    if not args.score_only:
        data_dir = repository / "data" / "transfer_probe"
        data_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(probe / "challenge.json", data_dir / "challenge.json")
        (data_dir / "class.txt").write_text("score\nserve\n", encoding="utf-8")
        patch_upstream(repository)
        command = [
            sys.executable, str(repository / "train_e2e_spatial.py"),
            "transfer_probe", str(probe / "frames"),
            "-m", "rny008_gsm", "-t", "gru", "--clip_len", "64",
            "--batch_size", "8", "--num_epochs", "1", "--criterion", "loss",
            "--num_workers", "0", "--eval_split", "none", "-s", str(output),
            "--eval_only", "--checkpoint_path", str(checkpoint),
        ]
        print("+", subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, cwd=repository, check=True)

    score_path = output / "pred-challenge.eval_only.score.json.gz"
    with gzip.open(score_path, "rt", encoding="utf-8") as handle:
        scores = json.load(handle)
    truth_by_video = {row["video"]: row for row in truth}
    threshold = float(criterion["score_threshold"])
    window = round(float(criterion["nms_window_seconds"]) * 25)
    tolerances = {
        "serve": round(float(criterion["matching"]["serve_tolerance_seconds"]) * 25),
        "score": round(float(criterion["matching"]["score_tolerance_seconds"]) * 25),
    }
    class_indexes = {"score": 1, "serve": 2}
    sources = []
    for video_name, frame_scores in sorted(scores.items()):
        row = truth_by_video[video_name]
        tp = fp = fn = 0
        per_class = {}
        for label, class_index in class_indexes.items():
            predicted = select_peaks(frame_scores, class_index, threshold, window)
            expected = [event["frame"] for event in row["events"]
                        if event["label"] == label]
            label_tp, label_fp, label_fn = match_events(
                expected, predicted, tolerances[label])
            tp += label_tp
            fp += label_fp
            fn += label_fn
            per_class[label] = {
                "tp": label_tp, "fp": label_fp, "fn": label_fn,
                "predictions": len(predicted), "truth": len(expected),
            }
        recall = tp / (tp + fn) if tp + fn else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        sources.append({"video": video_name, "tp": tp, "fp": fp, "fn": fn,
                        "recall": recall, "precision": precision,
                        "classes": per_class})
    macro_recall = sum(row["recall"] for row in sources) / len(sources)
    macro_precision = sum(row["precision"] for row in sources) / len(sources)
    accepted = (
        macro_recall >= float(criterion["minimum_macro_recall"])
        and macro_precision >= float(criterion["minimum_macro_precision"])
        and all(row["recall"] >= float(criterion["minimum_each_source_recall"])
                for row in sources)
    )
    report = {
        "schema_version": 1,
        "kind": "volleytag.stes-target-boundary-transfer-probe",
        "frozen_tests_used": False,
        "criterion": criterion,
        "sources": sources,
        "macro_recall": macro_recall,
        "macro_precision": macro_precision,
        "accepted": accepted,
        "full_vnl_pretraining_supported_by_transfer_probe": accepted,
    }
    (output / "transfer-report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
