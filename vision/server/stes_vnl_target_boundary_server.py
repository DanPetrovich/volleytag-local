#!/usr/bin/env python3
"""Run the gated VNL target-boundary experiment on the private Windows server.

The script deliberately uses only VNL train/validation data. VolleyTag frozen
matches are never mounted or referenced here.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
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


TARGET_CLASSES = {"serve", "score"}
UPSTREAM_FG_UPSAMPLE_ARGUMENT = 0.25
EVENT_CENTERED_CLIP_PROBABILITY = 0.75
CLIP_LEN = 64
SMOKE_FRAMES_PER_EPOCH = 2_000
PROFILE_FRAMES_PER_EPOCH = 10_000
FULL_FRAMES_PER_EPOCH = 100_000
TARGET_TRAIN_SECONDS = int(10.5 * 60 * 60)
MINIMUM_FULL_EPOCHS = 12
MAXIMUM_FULL_EPOCHS = 40
MINIMUM_LOSS_REDUCTION = 0.10
MINIMUM_TEMPORAL_MAP = 0.03
MINIMUM_SHUFFLE_LIFT = 0.25
SHUFFLE_REPEATS = 12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class EventLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, stage: str, status: str, **details: object) -> None:
        row = {"time": utc_now(), "stage": stage, "status": status, **details}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


def run(command: list[str], *, cwd: Path | None = None,
        env: dict[str, str] | None = None) -> None:
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def ensure_dependencies() -> None:
    required = {"timm": "timm", "tabulate": "tabulate"}
    missing = [package for module, package in required.items()
               if importlib.util.find_spec(module) is None]
    if missing:
        run([sys.executable, "-m", "pip", "install", *missing])


def locate_vnl(root: Path) -> Path:
    candidates = []
    for train_json in root.rglob("train.json"):
        parent = train_json.parent
        if (parent / "val.json").is_file() and (parent / "frames_224p").is_dir():
            candidates.append(parent)
    if len(candidates) != 1:
        raise RuntimeError(f"expected one VNL root under {root}, found {candidates}")
    return candidates[0]


def filter_annotations(source: Path, output: Path) -> tuple[list[dict], dict[str, int]]:
    payload = json.loads(source.read_text(encoding="utf-8"))
    events = 0
    for video in payload:
        video["events"] = [row for row in video.get("events", [])
                           if row.get("label") in TARGET_CLASSES]
        video["num_events"] = len(video["events"])
        events += len(video["events"])
    output.write_text(json.dumps(payload), encoding="utf-8")
    return payload, {"videos": len(payload), "events": events,
                     "frames": sum(int(row["num_frames"]) for row in payload)}


def validate_frames(frames_root: Path, splits: dict[str, list[dict]]) -> dict[str, int]:
    missing_videos = 0
    missing_boundary_frames = 0
    for rows in splits.values():
        for row in rows:
            folder = frames_root / row["video"]
            if not folder.is_dir():
                missing_videos += 1
                continue
            last = max(0, int(row["num_frames"]) - 1)
            for frame in (0, last):
                if not (folder / f"{frame:06d}.jpg").is_file():
                    missing_boundary_frames += 1
    result = {"missing_videos": missing_videos,
              "missing_boundary_frames": missing_boundary_frames}
    if any(result.values()):
        raise RuntimeError(f"dataset validation failed: {result}")
    return result


def patch_upstream(repository: Path) -> Path:
    training_file = repository / "train_e2e_spatial.py"
    source = training_file.read_text(encoding="utf-8")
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
    wandb_import = "import wandb  # Add wandb import"
    if source.count(wandb_import) != 1:
        raise RuntimeError("upstream wandb import changed")
    source = source.replace(
        wandb_import,
        "class _DisabledWandb:\n"
        "    @staticmethod\n"
        "    def init(*args, **kwargs):\n"
        "        return None\n\n"
        "    @staticmethod\n"
        "    def log(*args, **kwargs):\n"
        "        return None\n\n"
        "wandb = _DisabledWandb()",
        1,
    )
    pretrained_call = "                    pretrained=is_rgb,"
    if source.count(pretrained_call) < 1:
        raise RuntimeError("upstream RegNet pretrained argument changed")
    source = source.replace(
        pretrained_call,
        "                    pretrained=(is_rgb and not "
        "os.environ.get('VOLLEYTAG_INIT_CHECKPOINT')) ,",
        1,
    )
    # Nested worker_init_fn cannot be pickled by Windows' spawn start method.
    if source.count("            worker_init_fn=worker_init_fn,\n") != 2:
        raise RuntimeError("upstream DataLoader blocks changed")
    source = source.replace("            worker_init_fn=worker_init_fn,\n",
                            "            persistent_workers=True,\n")
    stdout_call = '        store_config("/dev/stdout", args, num_epochs, classes)'
    if source.count(stdout_call) != 1:
        raise RuntimeError("upstream stdout config call changed")
    source = source.replace(
        stdout_call,
        '        store_config(os.path.join(args.save_dir, "runtime-config.json"), '
        'args, num_epochs, classes)',
        1,
    )
    model_marker = "    if not args.eval_only:\n        classes, train_data, val_data, val_data_frames = _data"
    if source.count(model_marker) != 1:
        raise RuntimeError("upstream model marker changed")
    source = source.replace(
        model_marker,
        "    init_checkpoint = os.environ.get('VOLLEYTAG_INIT_CHECKPOINT')\n"
        "    if init_checkpoint and not args.eval_only and not args.resume:\n"
        "        print('Loading initialization checkpoint:', init_checkpoint)\n"
        "        model.load(torch.load(init_checkpoint, map_location='cuda'), strict=False)\n\n"
        + model_marker,
        1,
    )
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
    training_file.write_text(source, encoding="utf-8")
    return training_file


def prepare_repository(repository: Path, vnl: Path,
                       output: Path) -> tuple[Path, dict[str, list[dict]], dict]:
    training_file = patch_upstream(repository)
    data_dir = repository / "data" / "vnl_boundary"
    data_dir.mkdir(parents=True, exist_ok=True)
    splits: dict[str, list[dict]] = {}
    counts = {}
    for name in ("train.json", "val.json", "test.json"):
        splits[name], counts[name] = filter_annotations(vnl / name, data_dir / name)
    shutil.copy2(data_dir / "test.json", data_dir / "all.json")
    (data_dir / "class.txt").write_text("score\nserve\n", encoding="utf-8")
    validation = validate_frames(vnl / "frames_224p", splits)
    (output / "dataset-validation.json").write_text(json.dumps({
        "counts": counts, "file_validation": validation,
    }, indent=2) + "\n", encoding="utf-8")
    return training_file, splits, counts


def training_command(repository: Path, frames: Path, experiment: Path,
                     epochs: int, criterion: str,
                     start_val_epoch: int) -> list[str]:
    return [
        sys.executable, str(repository / "train_e2e_spatial.py"),
        "vnl_boundary", str(frames), "-m", "rny008_gsm", "-t", "gru",
        "--clip_len", str(CLIP_LEN), "--batch_size", "8",
        "--num_epochs", str(epochs), "--start_val_epoch", str(start_val_epoch),
        "--criterion", criterion, "--fg_upsample",
        str(UPSTREAM_FG_UPSAMPLE_ARGUMENT), "--num_workers", "2",
        "--eval_split", "challenge", "-s", str(experiment),
        "--wandb_project", "volleytag-stes-private-target-boundary-server",
    ]


def training_env(checkpoint: Path, *, skip_final_eval: bool) -> dict[str, str]:
    env = dict(os.environ)
    env["WANDB_MODE"] = "disabled"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["VOLLEYTAG_INIT_CHECKPOINT"] = str(checkpoint.resolve())
    if skip_final_eval:
        env["VOLLEYTAG_SKIP_FINAL_EVAL"] = "1"
    else:
        env.pop("VOLLEYTAG_SKIP_FINAL_EVAL", None)
    return env


def one_epoch(repository: Path, frames: Path, experiment: Path,
              checkpoint: Path) -> tuple[float, dict]:
    started = time.perf_counter()
    run(training_command(repository, frames, experiment, 1, "loss", 0),
        cwd=repository, env=training_env(checkpoint, skip_final_eval=True))
    seconds = time.perf_counter() - started
    history = json.loads((experiment / "loss.json").read_text(encoding="utf-8"))
    finite = len(history) == 1 and all(
        math.isfinite(float(history[0][key])) for key in ("train", "val"))
    return seconds, {"seconds": seconds, "finite_losses": finite,
                     "train_loss": history[0]["train"],
                     "val_loss": history[0]["val"]}


def replace_epoch_size(training_file: Path, old: int, new: int) -> None:
    source = training_file.read_text(encoding="utf-8")
    marker = f"EPOCH_NUM_FRAMES = {old}"
    if source.count(marker) != 1:
        raise RuntimeError(f"epoch-size marker missing: {marker}")
    training_file.write_text(source.replace(
        marker, f"EPOCH_NUM_FRAMES = {new}", 1), encoding="utf-8")


def monitor_training(command: list[str], repository: Path, experiment: Path,
                     env: dict[str, str], events: EventLog) -> float:
    print("+", subprocess.list2cmdline(command), flush=True)
    started = time.perf_counter()
    process = subprocess.Popen(command, cwd=repository, env=env)
    seen_epochs = 0
    while process.poll() is None:
        loss_path = experiment / "loss.json"
        if loss_path.is_file():
            try:
                history = json.loads(loss_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                history = []
            if len(history) > seen_epochs:
                for row in history[seen_epochs:]:
                    events.write("full_train", "epoch_complete", **row,
                                 elapsed_seconds=time.perf_counter() - started)
                seen_epochs = len(history)
        time.sleep(30)
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, command)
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
    return actual, shuffled, (actual - shuffled) / max(shuffled, 1e-12)


def cleanup_checkpoints(experiment: Path, keep_epoch: int) -> None:
    for checkpoint in experiment.glob("checkpoint_*.pt"):
        if checkpoint.name != f"checkpoint_{keep_epoch:03d}.pt":
            checkpoint.unlink()
    for optimizer in experiment.glob("optim_*.pt"):
        optimizer.unlink()


def main() -> None:
    args = parse_args()
    if os.name == "nt":
        # Keep the private workstation awake while this process owns the job.
        # This changes no persistent power setting and ends with the process.
        execution_state = 0x80000000 | 0x00000001
        if not ctypes.windll.kernel32.SetThreadExecutionState(execution_state):
            raise RuntimeError("failed to inhibit Windows sleep for training")
    workspace = args.workspace.resolve()
    output = workspace / "output"
    output.mkdir(parents=True, exist_ok=True)
    events = EventLog(output / "events.jsonl")
    events.path.write_text("", encoding="utf-8")
    events.write("startup", "complete", python=sys.version,
                 workspace=str(workspace))
    ensure_dependencies()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    events.write("gpu", "complete", name=torch.cuda.get_device_name(0),
                 torch=torch.__version__, cuda=torch.version.cuda)
    if not args.init_checkpoint.is_file():
        raise FileNotFoundError(args.init_checkpoint)
    vnl = locate_vnl(args.dataset_root.resolve())
    training_file, _, counts = prepare_repository(
        args.repository.resolve(), vnl, output)
    events.write("dataset_validation", "complete", counts=counts,
                 vnl_root=str(vnl))
    frames = vnl / "frames_224p"

    smoke_dir = output / "smoke"
    events.write("smoke", "started", frames=SMOKE_FRAMES_PER_EPOCH)
    smoke_seconds, smoke = one_epoch(
        args.repository, frames, smoke_dir, args.init_checkpoint)
    smoke["accepted"] = bool(smoke["finite_losses"])
    events.write("smoke", "complete", **smoke)
    if not smoke["accepted"]:
        raise RuntimeError("server smoke test produced non-finite losses")
    shutil.rmtree(smoke_dir)

    replace_epoch_size(training_file, SMOKE_FRAMES_PER_EPOCH,
                       PROFILE_FRAMES_PER_EPOCH)
    profile_dir = output / "profile"
    events.write("profile", "started", frames=PROFILE_FRAMES_PER_EPOCH)
    profile_seconds, profile = one_epoch(
        args.repository, frames, profile_dir, args.init_checkpoint)
    estimated_epoch_seconds = profile_seconds * (
        FULL_FRAMES_PER_EPOCH / PROFILE_FRAMES_PER_EPOCH)
    budgeted_epochs = int(TARGET_TRAIN_SECONDS // estimated_epoch_seconds)
    full_epochs = min(MAXIMUM_FULL_EPOCHS, budgeted_epochs)
    estimated_train_seconds = full_epochs * estimated_epoch_seconds
    profile.update({
        "estimated_full_epoch_seconds": estimated_epoch_seconds,
        "selected_full_epochs": full_epochs,
        "estimated_train_seconds": estimated_train_seconds,
        "target_train_seconds": TARGET_TRAIN_SECONDS,
        "minimum_full_epochs": MINIMUM_FULL_EPOCHS,
        "accepted": bool(profile["finite_losses"]
                         and full_epochs >= MINIMUM_FULL_EPOCHS),
    })
    events.write("profile", "complete", **profile)
    shutil.rmtree(profile_dir)
    if not profile["accepted"]:
        raise RuntimeError(
            "server profile failed the finite-loss or minimum-epoch time gate")

    replace_epoch_size(training_file, PROFILE_FRAMES_PER_EPOCH,
                       FULL_FRAMES_PER_EPOCH)
    experiment = output / "full"
    events.write("full_train", "started", epochs=full_epochs,
                 frames_per_epoch=FULL_FRAMES_PER_EPOCH,
                 estimated_seconds=estimated_train_seconds)
    train_seconds = monitor_training(
        training_command(args.repository, frames, experiment, full_epochs,
                         "map", full_epochs - 1),
        args.repository, experiment,
        training_env(args.init_checkpoint, skip_final_eval=False), events,
    )
    history = json.loads((experiment / "loss.json").read_text(encoding="utf-8"))
    first, last = float(history[0]["train"]), float(history[-1]["train"])
    loss_reduction = (first - last) / first
    predictions = experiment / f"pred-val.{full_epochs - 1}.recall.json.gz"
    temporal_map, shuffle_map, shuffle_lift = temporal_map_against_shuffle(
        args.repository, args.repository / "data/vnl_boundary/val.json", predictions)
    finite = len(history) == full_epochs and all(
        math.isfinite(float(row[key])) for row in history
        for key in ("train", "val"))
    accepted = (finite and loss_reduction >= MINIMUM_LOSS_REDUCTION
                and temporal_map >= MINIMUM_TEMPORAL_MAP
                and shuffle_lift >= MINIMUM_SHUFFLE_LIFT)
    report = {
        "schema_version": 1,
        "kind": "volleytag.stes-vnl-target-boundary-server",
        "target_classes": sorted(TARGET_CLASSES),
        "model": "ImageNet RegNet-Y 800MF + GSM + GRU temporal head",
        "counts": counts,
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
    (output / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    events.write("full_train", "complete", accepted=accepted,
                 temporal_map=temporal_map, shuffle_lift=shuffle_lift,
                 loss_reduction=loss_reduction, train_seconds=train_seconds)
    cleanup_checkpoints(experiment, full_epochs - 1)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        workspace_arg = None
        try:
            workspace_arg = parse_args().workspace.resolve()
            EventLog(workspace_arg / "output" / "events.jsonl").write(
                "fatal", "error", error=repr(error))
        finally:
            raise
