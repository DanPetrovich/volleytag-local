#!/usr/bin/env python3
"""Gated, cache-profiled VNL pretraining for rally boundary classes."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


WORK = Path("/kaggle/working")
OUTPUT = WORK / "stes-vnl-target-boundary-full"
EVENTS = OUTPUT / "events.jsonl"
CACHE = WORK / "vnl-target-boundary-frame-cache"
TARGET_CLASSES = {"serve", "score"}
UPSTREAM_FG_UPSAMPLE_ARGUMENT = 0.25
EVENT_CENTERED_CLIP_PROBABILITY = 0.75
CLIP_LEN = 64
PROFILE_FRAMES_PER_EPOCH = 10_000
FULL_FRAMES_PER_EPOCH = 100_000
FULL_EPOCHS = 12
READ_BENCHMARK_FRAMES = 2_048
HASH_CHECK_FRAMES = 32
MINIMUM_CACHE_SPEEDUP = 1.25
MINIMUM_CACHE_DECODE_FPS = 75.0
# Leave roughly two hours of a 12-hour Kaggle session for cache creation,
# profiling, final full-video validation, packaging and ordinary variance.
MAXIMUM_ESTIMATED_TRAIN_SECONDS = 9 * 60 * 60
MINIMUM_LOSS_REDUCTION = 0.10
MINIMUM_TEMPORAL_MAP = 0.03
MINIMUM_SHUFFLE_LIFT = 0.25
SHUFFLE_REPEATS = 12


def log(stage: str, status: str, **details: object) -> None:
    row = {
        "time": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "status": status,
        **details,
    }
    EVENTS.parent.mkdir(parents=True, exist_ok=True)
    with EVENTS.open("a") as handle:
        handle.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def run(command: list[str], *, cwd: Path | None = None,
        env: dict[str, str] | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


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


def filter_annotations(source: Path, output: Path) -> tuple[list[dict], dict[str, int]]:
    payload = json.loads(source.read_text())
    events = 0
    for video in payload:
        video["events"] = [row for row in video.get("events", [])
                           if row.get("label") in TARGET_CLASSES]
        video["num_events"] = len(video["events"])
        events += len(video["events"])
    output.write_text(json.dumps(payload))
    return payload, {"videos": len(payload), "events": events,
                     "frames": sum(int(row["num_frames"]) for row in payload)}


def patch_upstream(repository: Path) -> Path:
    training_file = repository / "train_e2e_spatial.py"
    source = training_file.read_text()
    if source.count("EPOCH_NUM_FRAMES = 500000") != 1:
        raise RuntimeError("upstream epoch-size constant changed")
    source = source.replace("EPOCH_NUM_FRAMES = 500000",
                            f"EPOCH_NUM_FRAMES = {PROFILE_FRAMES_PER_EPOCH}", 1)
    old_location_loss = "                    loss_loc = 0.0"
    if source.count(old_location_loss) == 1:
        source = source.replace(
            old_location_loss,
            "                    loss_loc = torch.tensor(0.0).to(self.device)", 1,
        )
    # Keep worker processes and their page caches alive across epochs.
    marker = "            worker_init_fn=worker_init_fn,\n        )"
    if source.count(marker) != 2:
        raise RuntimeError("upstream DataLoader blocks changed")
    source = source.replace(
        marker,
        "            worker_init_fn=worker_init_fn,\n"
        "            persistent_workers=True,\n        )",
    )
    # A profile epoch measures train/val throughput without paying for the
    # full-video post-training evaluator. Full training leaves this unset.
    final_eval = "    # Evaluate on VAL if not already done\n    eval_splits ="
    if source.count(final_eval) != 1:
        raise RuntimeError("upstream final evaluation block changed")
    source = source.replace(
        final_eval,
        "    # Evaluate on VAL if not already done\n"
        "    if os.environ.get('VOLLEYTAG_SKIP_FINAL_EVAL') == '1':\n"
        "        return\n"
        "    eval_splits =",
        1,
    )
    training_file.write_text(source)
    return training_file


def prepare_repository() -> tuple[Path, Path, Path, dict[str, list[dict]], dict]:
    source_repository = find_one("**/spot/train_e2e_spatial.py").parent
    repository = WORK / "spot-target-boundary-full"
    shutil.copytree(source_repository, repository,
                    ignore=shutil.ignore_patterns(".git"))
    training_file = patch_upstream(repository)
    vnl = find_one("**/vnl_1.5/frames_224p").parent
    data_dir = repository / "data" / "vnl_boundary"
    data_dir.mkdir(parents=True, exist_ok=True)
    splits: dict[str, list[dict]] = {}
    counts = {}
    for name in ("train.json", "val.json", "test.json"):
        splits[name], counts[name] = filter_annotations(vnl / name, data_dir / name)
    shutil.copy2(data_dir / "test.json", data_dir / "all.json")
    (data_dir / "class.txt").write_text("score\nserve\n")
    log("prepare", "complete", counts=counts)
    return repository, vnl / "frames_224p", training_file, splits, counts


def selected_frame_paths(splits: dict[str, list[dict]], seed: int,
                         count: int) -> list[Path]:
    rng = random.Random(seed)
    videos = splits["train.json"] + splits["val.json"]
    weights = [int(row["num_frames"]) for row in videos]
    paths = []
    for _ in range(count):
        row = rng.choices(videos, weights=weights, k=1)[0]
        frame = rng.randrange(int(row["num_frames"]))
        paths.append(Path(row["video"]) / f"{frame:06d}.jpg")
    return paths


def benchmark_decode(root: Path, paths: list[Path]) -> dict[str, float]:
    import torchvision

    started = time.perf_counter()
    checksum = 0
    for relative in paths:
        image = torchvision.io.read_image(str(root / relative))
        checksum = (checksum + int(image[0, 0, 0])) % 1_000_000_007
    seconds = time.perf_counter() - started
    return {"seconds": seconds, "frames_per_second": len(paths) / seconds,
            "checksum": checksum}


def copy_cache(source: Path, splits: dict[str, list[dict]]) -> dict[str, float | int]:
    videos = sorted({row["video"]
                     for name in ("train.json", "val.json")
                     for row in splits[name]})
    free_before = shutil.disk_usage(WORK).free
    if free_before < 15_000_000_000:
        raise RuntimeError(f"insufficient Kaggle working disk: {free_before} bytes")
    started = time.perf_counter()
    for index, video in enumerate(videos, start=1):
        destination = CACHE / video
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source / video, destination)
        if index % 100 == 0:
            log("cache_copy", "progress", videos_copied=index,
                videos_total=len(videos))
    seconds = time.perf_counter() - started
    return {"videos": len(videos), "seconds": seconds,
            "free_bytes_before": free_before,
            "free_bytes_after": shutil.disk_usage(WORK).free}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_cache(source: Path, paths: list[Path]) -> dict[str, int]:
    mismatches = 0
    missing = 0
    for relative in paths[:HASH_CHECK_FRAMES]:
        cached = CACHE / relative
        if not cached.is_file():
            missing += 1
        elif sha256(source / relative) != sha256(cached):
            mismatches += 1
    return {"checked": min(HASH_CHECK_FRAMES, len(paths)),
            "missing": missing, "hash_mismatches": mismatches}


def command(frames: Path, experiment: Path, epochs: int,
            criterion: str, start_val_epoch: int) -> list[str]:
    return [
        sys.executable, "train_e2e_spatial.py", "vnl_boundary", str(frames),
        "-m", "rny008_gsm", "-t", "gru", "--clip_len", str(CLIP_LEN),
        "--batch_size", "8", "--num_epochs", str(epochs),
        "--start_val_epoch", str(start_val_epoch),
        "--criterion", criterion,
        "--fg_upsample", str(UPSTREAM_FG_UPSAMPLE_ARGUMENT),
        "--num_workers", "2", "--eval_split", "challenge",
        "-s", str(experiment), "--wandb_project",
        "volleytag-stes-private-target-boundary-full",
    ]


def profile_training(repository: Path) -> tuple[Path, float, dict]:
    experiment = OUTPUT / "profile"
    env = dict(os.environ)
    env["VOLLEYTAG_SKIP_FINAL_EVAL"] = "1"
    started = time.perf_counter()
    run(command(CACHE, experiment, 1, "loss", 0), cwd=repository, env=env)
    seconds = time.perf_counter() - started
    history = json.loads((experiment / "loss.json").read_text())
    finite = len(history) == 1 and all(
        math.isfinite(float(history[0][key])) for key in ("train", "val"))
    frames_processed = PROFILE_FRAMES_PER_EPOCH * 1.25
    estimated = seconds * FULL_EPOCHS * (
        FULL_FRAMES_PER_EPOCH / PROFILE_FRAMES_PER_EPOCH)
    report = {
        "seconds": seconds,
        "effective_frames_per_second": frames_processed / seconds,
        "estimated_full_train_seconds": estimated,
        "finite_losses": finite,
        "accepted": finite and estimated <= MAXIMUM_ESTIMATED_TRAIN_SECONDS,
    }
    return experiment, estimated, report


def monitor_training(command_line: list[str], repository: Path,
                     experiment: Path) -> float:
    print("+", " ".join(command_line), flush=True)
    started = time.perf_counter()
    process = subprocess.Popen(command_line, cwd=repository)
    seen_epochs = 0
    while process.poll() is None:
        loss_path = experiment / "loss.json"
        if loss_path.is_file():
            try:
                history = json.loads(loss_path.read_text())
            except (json.JSONDecodeError, OSError):
                history = []
            if len(history) > seen_epochs:
                for row in history[seen_epochs:]:
                    log("full_train", "epoch_complete", **row,
                        elapsed_seconds=time.perf_counter() - started)
                seen_epochs = len(history)
        time.sleep(30)
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, command_line)
    return time.perf_counter() - started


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
    rng = random.Random(20261114)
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


def cleanup_checkpoints(experiment: Path, keep_epoch: int) -> None:
    for checkpoint in experiment.glob("checkpoint_*.pt"):
        if checkpoint.name != f"checkpoint_{keep_epoch:03d}.pt":
            checkpoint.unlink()
    for optimizer in experiment.glob("optim_*.pt"):
        optimizer.unlink()


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    EVENTS.write_text("")
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    log("dependencies", "started")
    ensure_dependencies()
    log("dependencies", "complete")
    repository, source_frames, training_file, splits, counts = prepare_repository()

    paths = selected_frame_paths(splits, 20261114, READ_BENCHMARK_FRAMES)
    log("source_benchmark", "started", frames=len(paths))
    source_benchmark = benchmark_decode(source_frames, paths)
    log("source_benchmark", "complete", **source_benchmark)

    log("cache_copy", "started")
    cache_copy = copy_cache(source_frames, splits)
    verification = verify_cache(source_frames, paths)
    cache_benchmark = benchmark_decode(CACHE, paths)
    speedup = (cache_benchmark["frames_per_second"] /
               source_benchmark["frames_per_second"])
    cache_accepted = (
        verification["missing"] == 0
        and verification["hash_mismatches"] == 0
        and source_benchmark["checksum"] == cache_benchmark["checksum"]
        and speedup >= MINIMUM_CACHE_SPEEDUP
        and cache_benchmark["frames_per_second"] >= MINIMUM_CACHE_DECODE_FPS
    )
    cache_report = {
        "copy": cache_copy,
        "verification": verification,
        "source": source_benchmark,
        "cached": cache_benchmark,
        "speedup": speedup,
        "minimum_speedup": MINIMUM_CACHE_SPEEDUP,
        "minimum_cached_decode_fps": MINIMUM_CACHE_DECODE_FPS,
        "accepted": cache_accepted,
    }
    log("cache_benchmark", "complete", **cache_report)
    if not cache_accepted:
        (OUTPUT / "report.json").write_text(json.dumps({
            "schema_version": 1,
            "kind": "volleytag.stes-vnl-target-boundary-full",
            "stage": "cache_benchmark",
            "accepted": False,
            "cache": cache_report,
        }, indent=2) + "\n")
        return

    log("profile", "started", frames_per_epoch=PROFILE_FRAMES_PER_EPOCH)
    profile_experiment, estimated, profile = profile_training(repository)
    log("profile", "complete", **profile)
    shutil.rmtree(profile_experiment)
    if not profile["accepted"]:
        (OUTPUT / "report.json").write_text(json.dumps({
            "schema_version": 1,
            "kind": "volleytag.stes-vnl-target-boundary-full",
            "stage": "profile",
            "accepted": False,
            "cache": cache_report,
            "profile": profile,
        }, indent=2) + "\n")
        return

    source = training_file.read_text()
    old = f"EPOCH_NUM_FRAMES = {PROFILE_FRAMES_PER_EPOCH}"
    if source.count(old) != 1:
        raise RuntimeError("profile epoch-size constant missing")
    training_file.write_text(source.replace(
        old, f"EPOCH_NUM_FRAMES = {FULL_FRAMES_PER_EPOCH}", 1))
    experiment = OUTPUT / "full"
    log("full_train", "started", epochs=FULL_EPOCHS,
        frames_per_epoch=FULL_FRAMES_PER_EPOCH,
        estimated_seconds=estimated)
    train_seconds = monitor_training(
        command(CACHE, experiment, FULL_EPOCHS, "map", FULL_EPOCHS - 1),
        repository, experiment,
    )
    history = json.loads((experiment / "loss.json").read_text())
    first, last = float(history[0]["train"]), float(history[-1]["train"])
    loss_reduction = (first - last) / first
    predictions = experiment / f"pred-val.{FULL_EPOCHS - 1}.recall.json.gz"
    temporal_map, shuffle_map, shuffle_lift = temporal_map_against_shuffle(
        repository, repository / "data/vnl_boundary/val.json", predictions)
    finite = len(history) == FULL_EPOCHS and all(
        math.isfinite(float(row[key])) for row in history
        for key in ("train", "val"))
    accepted = (finite and loss_reduction >= MINIMUM_LOSS_REDUCTION
                and temporal_map >= MINIMUM_TEMPORAL_MAP
                and shuffle_lift >= MINIMUM_SHUFFLE_LIFT)
    report = {
        "schema_version": 1,
        "kind": "volleytag.stes-vnl-target-boundary-full",
        "target_classes": sorted(TARGET_CLASSES),
        "model": "ImageNet RegNet-Y 800MF + GSM + GRU temporal head",
        "counts": counts,
        "cache": cache_report,
        "profile": profile,
        "epochs": len(history),
        "frames_per_epoch": FULL_FRAMES_PER_EPOCH,
        "event_centered_clip_probability": EVENT_CENTERED_CLIP_PROBABILITY,
        "upstream_fg_upsample_argument": UPSTREAM_FG_UPSAMPLE_ARGUMENT,
        "train_seconds": train_seconds,
        "train_loss_first": first,
        "train_loss_last": last,
        "train_loss_reduction": loss_reduction,
        "temporal_val_map": temporal_map,
        "shuffle_temporal_map": shuffle_map,
        "temporal_map_relative_lift_over_shuffle": shuffle_lift,
        "minimum_loss_reduction": MINIMUM_LOSS_REDUCTION,
        "minimum_temporal_map": MINIMUM_TEMPORAL_MAP,
        "minimum_shuffle_relative_lift": MINIMUM_SHUFFLE_LIFT,
        "finite_losses": finite,
        "accepted": accepted,
        "transfer_authorized": accepted,
    }
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    log("full_train", "complete", accepted=accepted,
        temporal_map=temporal_map, shuffle_lift=shuffle_lift,
        loss_reduction=loss_reduction, train_seconds=train_seconds)
    cleanup_checkpoints(experiment, FULL_EPOCHS - 1)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        log("fatal", "error", error=repr(error))
        raise
    finally:
        if CACHE.exists():
            shutil.rmtree(CACHE)
            log("cache_cleanup", "complete")
