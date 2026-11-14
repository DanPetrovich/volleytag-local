#!/usr/bin/env python3
"""Gated VNL sanity for the target rally-boundary classes serve and score."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


WORK = Path("/kaggle/working")
OUTPUT = WORK / "stes-vnl-target-boundary-sanity"
EVENTS = OUTPUT / "events.jsonl"
TARGET_CLASSES = {"serve", "score"}
SMOKE_EPOCHS = 2
SMOKE_FRAMES_PER_EPOCH = 1000
SANITY_EPOCHS = 5
SANITY_FRAMES_PER_EPOCH = 10000
# Upstream samples a foreground clip when random.random() >= fg_upsample,
# despite the argument name suggesting the opposite. Passing 0.25 therefore
# gives the intended 75% event-centred clips.
UPSTREAM_FG_UPSAMPLE_ARGUMENT = 0.25
EVENT_CENTERED_CLIP_PROBABILITY = 0.75
MINIMUM_LOSS_REDUCTION = 0.10
MINIMUM_TEMPORAL_MAP = 0.02
MINIMUM_SHUFFLE_LIFT = 0.25
SHUFFLE_REPEATS = 12


def log(stage: str, status: str, **details: object) -> None:
    row = {
        "time": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "status": status,
        **details,
    }
    with EVENTS.open("a") as handle:
        handle.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def run(command: list[str], *, cwd: Path | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def find_one(pattern: str) -> Path:
    matches = list(Path("/kaggle/input").glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"expected one match for {pattern}, found {matches}")
    return matches[0]


def ensure_dependencies() -> None:
    required = {"timm": "timm", "tabulate": "tabulate",
                "easydict": "easydict", "wandb": "wandb"}
    missing = [package for module, package in required.items()
               if importlib.util.find_spec(module) is None]
    if missing:
        run([sys.executable, "-m", "pip", "install", "-q", *missing])


def filter_annotations(source: Path, output: Path) -> dict[str, int]:
    payload = json.loads(source.read_text())
    events = 0
    for video in payload:
        video["events"] = [row for row in video.get("events", [])
                           if row.get("label") in TARGET_CLASSES]
        video["num_events"] = len(video["events"])
        events += len(video["events"])
    output.write_text(json.dumps(payload))
    return {"videos": len(payload), "events": events}


def prepare_repository() -> tuple[Path, Path, Path]:
    source_repository = find_one("**/spot/train_e2e_spatial.py").parent
    repository = WORK / "spot-target-boundary"
    shutil.copytree(source_repository, repository, ignore=shutil.ignore_patterns(".git"))
    training_file = repository / "train_e2e_spatial.py"
    source = training_file.read_text()
    if source.count("EPOCH_NUM_FRAMES = 500000") != 1:
        raise RuntimeError("upstream epoch-size constant changed")
    source = source.replace("EPOCH_NUM_FRAMES = 500000",
                            f"EPOCH_NUM_FRAMES = {SMOKE_FRAMES_PER_EPOCH}", 1)
    old_location_loss = "                    loss_loc = 0.0"
    if source.count(old_location_loss) == 1:
        source = source.replace(
            old_location_loss,
            "                    loss_loc = torch.tensor(0.0).to(self.device)", 1,
        )
    training_file.write_text(source)

    vnl = find_one("**/vnl_1.5/frames_224p").parent
    data_dir = repository / "data" / "vnl_boundary"
    data_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name in ("train.json", "val.json", "test.json"):
        counts[name] = filter_annotations(vnl / name, data_dir / name)
    shutil.copy2(data_dir / "test.json", data_dir / "all.json")
    (data_dir / "class.txt").write_text("score\nserve\n")
    log("prepare", "complete", counts=counts)
    return repository, vnl / "frames_224p", training_file


def train(repository: Path, frames: Path, name: str, epochs: int) -> Path:
    experiment = OUTPUT / name
    run([
        sys.executable, "train_e2e_spatial.py", "vnl_boundary", str(frames),
        "-m", "rny008_gsm", "-t", "gru", "--clip_len", "64",
        "--batch_size", "8", "--num_epochs", str(epochs),
        "--start_val_epoch", str(epochs - 1),
        "--fg_upsample", str(UPSTREAM_FG_UPSAMPLE_ARGUMENT),
        "--num_workers", "2", "--eval_split", "challenge",
        "-s", str(experiment), "--wandb_project",
        "volleytag-stes-private-target-boundary",
    ], cwd=repository)
    return experiment


def validate_smoke(experiment: Path) -> dict:
    history = json.loads((experiment / "loss.json").read_text())
    checkpoints = sorted(experiment.glob("checkpoint_*.pt"))
    predictions = sorted(experiment.glob("pred-val.*.recall.json.gz"))
    finite = all(math.isfinite(float(row[key]))
                 for row in history for key in ("train", "val"))
    accepted = (len(history) == SMOKE_EPOCHS and len(checkpoints) == SMOKE_EPOCHS
                and bool(predictions) and finite)
    return {"epochs": len(history), "checkpoints": len(checkpoints),
            "prediction_files": len(predictions), "finite_losses": finite,
            "accepted": accepted}


def temporal_map_against_shuffle(repository: Path, truth_path: Path,
                                 predictions_path: Path) -> tuple[float, float, float]:
    sys.path.insert(0, str(repository))
    from util.eval import non_maximum_supression
    from util.io import load_gz_json, load_json
    from util.score import compute_mAPs

    truth = load_json(str(truth_path))
    predictions = load_gz_json(str(predictions_path))
    lengths = {item["video"]: item["num_frames"] for item in truth}

    def score(items: list[dict]) -> float:
        maps, _ = compute_mAPs(
            truth, non_maximum_supression(copy.deepcopy(items), 1),
            tolerances=[0, 1, 2, 4],
        )
        return float(statistics.mean(maps))

    actual = score(predictions)
    rng = random.Random(20261113)
    shuffled_scores = []
    for _ in range(SHUFFLE_REPEATS):
        shuffled = copy.deepcopy(predictions)
        for video in shuffled:
            for event in video["events"]:
                event["frame"] = rng.randrange(lengths[video["video"]])
        shuffled_scores.append(score(shuffled))
    shuffled = float(statistics.mean(shuffled_scores))
    lift = (actual - shuffled) / max(shuffled, 1e-12)
    return actual, shuffled, lift


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    EVENTS.write_text("")
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    log("dependencies", "started")
    ensure_dependencies()
    log("dependencies", "complete")
    repository, frames, training_file = prepare_repository()

    log("smoke", "started", epochs=SMOKE_EPOCHS,
        frames_per_epoch=SMOKE_FRAMES_PER_EPOCH)
    smoke = validate_smoke(train(repository, frames, "smoke", SMOKE_EPOCHS))
    log("smoke", "complete", **smoke)
    if not smoke["accepted"]:
        raise SystemExit("target-boundary smoke acceptance failed")

    source = training_file.read_text()
    old = f"EPOCH_NUM_FRAMES = {SMOKE_FRAMES_PER_EPOCH}"
    if source.count(old) != 1:
        raise RuntimeError("smoke epoch-size constant missing")
    training_file.write_text(source.replace(
        old, f"EPOCH_NUM_FRAMES = {SANITY_FRAMES_PER_EPOCH}", 1))
    log("sanity", "started", epochs=SANITY_EPOCHS,
        frames_per_epoch=SANITY_FRAMES_PER_EPOCH)
    experiment = train(repository, frames, "sanity", SANITY_EPOCHS)
    history = json.loads((experiment / "loss.json").read_text())
    train_first, train_last = float(history[0]["train"]), float(history[-1]["train"])
    loss_reduction = (train_first - train_last) / train_first
    predictions = experiment / f"pred-val.{SANITY_EPOCHS - 1}.recall.json.gz"
    temporal_map, shuffle_map, shuffle_lift = temporal_map_against_shuffle(
        repository, repository / "data/vnl_boundary/val.json", predictions)
    finite = all(math.isfinite(float(row[key]))
                 for row in history for key in ("train", "val"))
    accepted = (len(history) == SANITY_EPOCHS and finite
                and loss_reduction >= MINIMUM_LOSS_REDUCTION
                and temporal_map >= MINIMUM_TEMPORAL_MAP
                and shuffle_lift >= MINIMUM_SHUFFLE_LIFT)
    report = {
        "schema_version": 1,
        "kind": "volleytag.stes-vnl-target-boundary-sanity",
        "target_classes": sorted(TARGET_CLASSES),
        "model": "ImageNet RegNet-Y 800MF + GSM + GRU temporal head",
        "smoke": smoke,
        "epochs": len(history),
        "frames_per_epoch": SANITY_FRAMES_PER_EPOCH,
        "event_centered_clip_probability": EVENT_CENTERED_CLIP_PROBABILITY,
        "upstream_fg_upsample_argument": UPSTREAM_FG_UPSAMPLE_ARGUMENT,
        "train_loss_first": train_first,
        "train_loss_last": train_last,
        "train_loss_reduction": loss_reduction,
        "temporal_val_map": temporal_map,
        "shuffle_temporal_map": shuffle_map,
        "temporal_map_relative_lift_over_shuffle": shuffle_lift,
        "minimum_loss_reduction": MINIMUM_LOSS_REDUCTION,
        "minimum_temporal_map": MINIMUM_TEMPORAL_MAP,
        "minimum_shuffle_relative_lift": MINIMUM_SHUFFLE_LIFT,
        "finite_losses": finite,
        "accepted": accepted,
        "full_pretraining_authorized": accepted,
    }
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    log("sanity", "complete", accepted=accepted, temporal_map=temporal_map,
        shuffle_lift=shuffle_lift, loss_reduction=loss_reduction)
    for checkpoint in sorted(experiment.glob("checkpoint_*.pt"))[:-1]:
        checkpoint.unlink()
    for optimizer in experiment.glob("optim_*.pt"):
        optimizer.unlink()
    shutil.rmtree(repository)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        log("fatal", "error", error=repr(error))
        raise
