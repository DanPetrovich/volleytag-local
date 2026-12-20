#!/usr/bin/env python3
"""Evaluate a fixed offline rally proposal model or build non-destructive player hints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from build_dense_rally_state_samples import build_samples, raw_replay_intervals, replay_exclusions
from evaluate_ball_state_late_fusion import fit_scores
from evaluate_long_context_rally_state import decode, evaluate, safe_matches, source_context

# These identify the existing development assets only. The extra fragment is never fit.
TRAINING = (
    (10, "keaz", "420-900", ""),
    (11, "far2", "100-580", "far2-"),
    (12, "oldstraight", "205-505", "oldstraight-"),
)
EXTRA = (10, "keaz", "900-1250", "keaz2-")
RADII = (1, 2, 4, 8)
C = 0.003
DECODER = dict(threshold=0.3, smoothing_radius=0, bridge_s=0.0,
               minimum_active_s=2.0, padding_s=1.5)
TOLERANCE = 3.0
REVIEW_MARGIN = 2.0
ROOT = Path("vision/runs/rally-boundary-training-v1")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def aligned(path: Path, source: int, ids: list[str], width: int) -> np.ndarray:
    """A raw cache may include replay frames and stale labels. Join solely by source + ID."""
    with np.load(path, allow_pickle=False) as data:
        keys = data["item_ids"].astype(str).tolist()
        values = data["features"]
        sources = data["sources"]
    index = {key: i for i, key in enumerate(keys)}
    if (len(index) != len(keys) or values.shape != (len(keys), width)
            or sources.shape != (len(keys),) or not np.all(sources == source)
            or len(set(ids)) != len(ids) or set(ids) - index.keys()):
        raise ValueError(f"misaligned feature cache: {path.name}")
    return values[[index[key] for key in ids]]


def development(root: Path, spec: tuple, *, exact: bool = False,
                groups: tuple = ("motion", "ball"), extra_ball: Path | None = None) -> dict:
    source, name, interval, prefix = spec
    key = f"source-{name}-{interval}"
    path = root / f"{key}-queue.json"
    queue = read(path)
    audit = "" if spec == EXTRA else "-audit"
    labels = read(root / f"{key}{audit}-results.json")
    if spec != EXTRA:
        answers = labels.get("audit_answers", {})
        if any(answers.get(row["id"], {}).get("decision") not in {"correct", "adjusted", "added"}
               for row in labels["rallies"]):
            raise ValueError("incomplete interval audit")
    mask = read(root / f"replay-intervals-training-{name}.json")
    exclusions = (raw_replay_intervals if exact else replay_exclusions)(mask, queue["video"])
    dense, _ = build_samples(queue, labels, source, 1.0, 0, exclusions, queue_path=path)
    items = dense["items"]
    times = np.asarray([row["time_s"] for row in items])
    ids = [row["id"] for row in items]
    widths = {"motion": 38, "ball": 51, "r3d": 512}
    arrays = []
    for group in groups:
        cache = root / f"{prefix}dense-state-1s-{group}.npz"
        if group == "ball" and spec == EXTRA and extra_ball is not None:
            cache = extra_ball
        arrays.append(aligned(cache, source, ids, widths[group]))
    return dict(name=name, video=queue["video"], start_s=queue["start_s"], end_s=queue["end_s"],
                times=times, features=source_context(times, np.hstack(arrays), RADII),
                labels=np.asarray([row["rally_id"] is not None for row in items]),
                rallies=dense["rallies"], step_s=1.0)


def assess(training: list[dict], held: dict) -> dict:
    scores = fit_scores(training, held, C)
    return evaluate(held, scores, DECODER, TOLERANCE)


def calibration_offsets(source: dict, rows: list[dict]) -> list[tuple[float, float]]:
    """Signed errors around the midpoint of the acceptable margin, on calibration data only."""
    offsets = []
    for truth in source["rallies"]:
        def iou(row):
            overlap = min(truth["end_s"], row["end_s"]) - max(truth["start_s"], row["start_s"])
            span = max(truth["end_s"], row["end_s"]) - min(truth["start_s"], row["start_s"])
            return overlap / span
        if rows:
            best = max(rows, key=iou)
            if iou(best) > 0:
                offsets.append((truth["start_s"] - best["start_s"] - TOLERANCE / 2,
                                best["end_s"] - truth["end_s"] - TOLERANCE / 2))
    return offsets


def boundary_diagnostic(sources: list[dict], folds: list[dict]) -> list[dict]:
    """Check time bias with reciprocal inner folds. This never changes player hints."""
    results = []
    for held, fold in zip(sources, folds, strict=True):
        a, b = [s for s in sources if s is not held]
        offsets = (calibration_offsets(b, assess([a], b)["predictions"])
                   + calibration_offsets(a, assess([b], a)["predictions"]))
        lead, lag = np.median(offsets, axis=0).tolist() if offsets else (0., 0.)
        original = fold["predictions"]
        shifted = [dict(start_s=r["start_s"] + lead, end_s=r["end_s"] - lag)
                   for r in original if r["start_s"] + lead < r["end_s"] - lag]
        truth = held["rallies"]
        results.append(dict(evaluation=held["name"], start_shift_s=lead, end_shift_s=-lag,
                            candidates=len(shifted), matches=len(safe_matches(truth, shifted, TOLERANCE)),
                            covered_before=len(safe_matches(truth, original, float("inf"))),
                            covered_after=len(safe_matches(truth, shifted, float("inf")))))
    return results


def loso(sources: list[dict]) -> dict:
    if len({row["video"] for row in sources}) != len(sources) or len(sources) < 2:
        raise ValueError("need distinct development videos")
    folds = [assess([s for s in sources if s is not held], held) for held in sources]
    recall = float(np.mean([f["recall"] for f in folds]))
    precision = float(np.mean([f["precision"] for f in folds]))
    minimum = min(f["recall"] for f in folds)
    return dict(folds=folds, macro_recall=recall, macro_precision=precision,
                minimum_fold_recall=minimum,
                sanity_passed=recall >= .5 and minimum >= .3 and precision >= .3,
                product_passed=recall == 1 and precision >= .7)


def review_windows(rows: list[dict], start: float, end: float) -> list[dict]:
    """Extra playback context only. Never feed these windows into boundary metrics."""
    windows = []
    for row in rows:
        left = max(start, row["start_s"] - REVIEW_MARGIN)
        right = min(end, row["end_s"] + REVIEW_MARGIN)
        if windows and left <= windows[-1]["end_s"]:
            windows[-1]["end_s"] = max(windows[-1]["end_s"], right)
        else:
            windows.append({"start_s": left, "end_s": right})
    return windows


def predict(training: list[dict], path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        video = str(data["video"].item())
        start, end = float(data["start_s"]), float(data["end_s"])
        times, features = data["times"], data["features"]
        intervals = data["replay_intervals"]
    if (not np.isfinite([start, end]).all() or start < 0 or not start < end
            or features.shape != (len(times), 89) or not len(times)
            or times[0] < start or times[-1] > end
            or intervals.ndim != 2 or intervals.shape[1] != 2
            or not np.isfinite(intervals).all() or np.any(intervals[:, 1] < intervals[:, 0])):
        raise ValueError("invalid review feature cache")
    # Match the original +/-2 s exclusion used by the locked development model.
    keep = np.ones(len(times), dtype=bool)
    for left, right in intervals:
        keep &= (times < left - 2) | (times > right + 2)
    if not keep.any():
        raise ValueError("no usable samples after replay exclusion")
    times = times[keep]
    held = {"features": source_context(times, features[keep], RADII)}
    rows = decode(times, fit_scores(training, held, C), 1.0, **DECODER)
    return dict(kind="volleytag.rally-assist.v1", video=video, start_s=start, end_s=end,
                candidates=rows, windows=review_windows(rows, start, end))


def report(root: Path, sources: list[dict], extra_ball: Path | None, ablate: bool) -> dict:
    result = dict(kind="volleytag.rally-assist-development.v1", frozen_tests_used=False,
                  protocol="development LOSO of segmentation head only; offline clip calibration",
                  logistic_c=C, radii_s=RADII, decoder=DECODER, maximum_padding_s=TOLERANCE,
                  motion_ball=loso(sources))
    if ablate:
        result["boundary_diagnostic"] = boundary_diagnostic(sources, result["motion_ball"]["folds"])
        for name, groups, exact in (("motion", ("motion",), False),
                                    ("ball", ("ball",), False),
                                    ("all", ("r3d", "motion", "ball"), False),
                                    ("exact_mask", ("motion", "ball"), True)):
            result[name] = loso([development(root, s, groups=groups, exact=exact) for s in TRAINING])
    if extra_ball:
        held = development(root, EXTRA, extra_ball=extra_ball)
        if any(s["video"] == held["video"] and s["end_s"] >= held["start_s"] for s in sources):
            raise ValueError("extra fragment overlaps training")
        extra = assess(sources, held)
        result["extra"] = extra
        result["extra_passed"] = (extra["truth"] == 13 and extra["matches"] >= 7
                                  and extra["precision"] >= .3)
        result["extra_other_cameras"] = assess(
            [s for s in sources if s["video"] != held["video"]], held)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ablate", action="store_true", help="compare feature groups and masks")
    parser.add_argument("--extra-ball", type=Path, help="check the disjoint development fragment")
    parser.add_argument("--predict", type=Path, help="unlabelled extract_review_features.py NPZ")
    args = parser.parse_args()
    if args.predict and (args.extra_ball or args.ablate):
        parser.error("prediction and evaluation are separate workflows")
    output = args.output.resolve()
    runs = Path("vision/runs").resolve()
    if runs not in output.parents or output.suffix != ".json":
        parser.error("save a new private JSON under vision/runs/")
    sources = [development(args.root, s) for s in TRAINING]
    if args.predict:
        result = predict(sources, args.predict)
        video = Path(result["video"]).resolve()
        if runs not in video.parents or not video.is_file():
            parser.error("expected a local project video under vision/runs/")
        result["video"] = video.relative_to(Path.cwd()).as_posix()
    else:
        result = report(args.root, sources, args.extra_ball, args.ablate)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    if args.predict:
        relative = output.relative_to(Path.cwd()).as_posix()
        query = urlencode(dict(assist="/" + relative, match="assist-" + relative))
        print(f"web/index.html?{query}")
    else:
        print(json.dumps({key: {k: v for k, v in value.items()
                                if k not in ("folds", "predictions", "details")}
                          for key, value in result.items() if isinstance(value, dict)}, indent=2))


if __name__ == "__main__":
    main()
