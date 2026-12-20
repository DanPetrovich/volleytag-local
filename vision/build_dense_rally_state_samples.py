#!/usr/bin/env python3
"""Build dense active/dead samples from exact reviewed rally intervals."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def validate_rallies(rallies: list[dict], start_s: float, end_s: float) -> None:
    previous_end = start_s
    for row in rallies:
        start, end = float(row["start_s"]), float(row["end_s"])
        if start < previous_end or end <= start or end > end_s:
            raise ValueError("rallies must be ordered, non-overlapping, and inside the queue")
        if row.get("start_confidence") not in {"exact", "inferred"}:
            raise ValueError("missing start confidence")
        if row.get("end_confidence") not in {"exact", "inferred"}:
            raise ValueError("missing end confidence")
        previous_end = end


def _replay_source(payload: dict, video: str) -> dict:
    if payload.get("frozen_tests_used") is not False:
        raise ValueError("replay metadata must explicitly be non-frozen")
    matches = [row for row in payload.get("sources", {}).values()
               if row.get("video") == video]
    if not video or len(matches) != 1:
        raise ValueError("could not resolve replay metadata for training video")
    if matches[0].get("frozen_tests_used", False) is not False:
        raise ValueError("frozen replay source cannot be used for training")
    return matches[0]


def replay_exclusions(payload: dict, video: str) -> list[dict]:
    return _replay_source(payload, video).get("exclude_intervals", [])


def raw_replay_intervals(payload: dict, video: str) -> list[dict]:
    """Union unpadded replay pairs and all bumpers, including unpaired runs."""
    source = _replay_source(payload, video)
    intervals = []
    for key in ("replay_pairs", "purple_runs"):
        if not isinstance(source.get(key), list):
            raise ValueError(f"missing or invalid {key} for exact replay mask")
        for row in source[key]:
            try:
                start, end = float(row["start_s"]), float(row["end_s"])
            except (TypeError, KeyError, ValueError) as error:
                raise ValueError(f"invalid interval in {key}") from error
            if not (0 <= start < end and math.isfinite(end)):
                raise ValueError(f"invalid interval in {key}")
            intervals.append((start, end))
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1]["end_s"]:
            merged[-1]["end_s"] = max(merged[-1]["end_s"], end)
        else:
            merged.append({"start_s": start, "end_s": end})
    return merged


def build_samples(queue: dict, results: dict, source: int, step_s: float,
                  development_rallies: int,
                  exclude_intervals: list[dict] | None = None, *,
                  queue_path: Path | None = None) -> tuple[dict, dict]:
    for payload in (queue, results):
        if (payload.get("frozen_tests_used") is not False
                or payload.get("split") not in {"train", "calibration"}):
            raise ValueError("queue and results must explicitly use a non-frozen training split")
    if queue["split"] != results["split"]:
        raise ValueError("queue and results split mismatch")
    if not queue.get("video") or results.get("video", queue["video"]) != queue["video"]:
        raise ValueError("queue and results video mismatch")
    # Browser exports identify their video indirectly through the queue path.
    if queue_path is not None and (not results.get("queue")
                                   or Path(results["queue"]).resolve() != queue_path.resolve()):
        raise ValueError("results belong to a different queue")
    if step_s <= 0:
        raise ValueError("step_s must be positive")
    if results.get("pending_start") is not None:
        raise ValueError("review has an unfinished rally")
    rallies = results.get("rallies", [])
    if not 0 <= development_rallies < len(rallies):
        raise ValueError("development_rallies must be smaller than the rally count")
    validate_rallies(rallies, float(queue["start_s"]), float(queue["end_s"]))
    split_s = (float(queue["start_s"]) if development_rallies == 0 else
               (float(rallies[development_rallies - 1]["end_s"])
                + float(rallies[development_rallies]["start_s"])) / 2)
    exclusions = exclude_intervals or []
    items, answers, excluded_replay_samples = [], {}, 0
    timestamp = float(queue["start_s"]) + 3.0
    last_usable = float(queue["end_s"]) - 2.0
    while timestamp <= last_usable + 1e-6:
        if any(float(row["start_s"]) <= timestamp <= float(row["end_s"])
               for row in exclusions):
            excluded_replay_samples += 1
            timestamp += step_s
            continue
        active = next((row for row in rallies
                       if float(row["start_s"]) <= timestamp <= float(row["end_s"])), None)
        item_id = f"dense-rally-s{source}-t{timestamp:.3f}"
        partition = "development" if timestamp < split_s else "evaluation"
        items.append({
            "id": item_id,
            "source": source,
            "video": queue["video"],
            "time_s": round(timestamp, 3),
            "partition": partition,
            "rally_id": active["id"] if active else None,
        })
        answers[item_id] = {"decision": "active_play" if active else "dead_ball"}
        timestamp += step_s
    queue_payload = {
        "schema_version": 1,
        "kind": "volleytag.dense-rally-state-queue",
        "frozen_tests_used": False,
        "source": source,
        "video": queue["video"],
        "start_s": queue["start_s"],
        "end_s": queue["end_s"],
        "step_s": step_s,
        "split_s": split_s,
        "development_rallies": development_rallies,
        "evaluation_rallies": len(rallies) - development_rallies,
        "replay_mask_enabled": bool(exclusions),
        "excluded_replay_samples": excluded_replay_samples,
        "rallies": rallies,
        "items": items,
    }
    result_payload = {
        "schema_version": 1,
        "kind": "volleytag.dense-rally-state-results",
        "frozen_tests_used": False,
        "answers": answers,
    }
    return queue_payload, result_payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("queue", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--source", type=int, required=True)
    parser.add_argument("--step-s", type=float, default=1.0)
    parser.add_argument("--development-rallies", type=int, required=True)
    parser.add_argument("--replay-intervals", type=Path, required=True)
    parser.add_argument("--exact-replay-mask", action="store_true",
                        help="Exclude replay pairs and bumpers without extra padding")
    parser.add_argument("--queue-output", type=Path, required=True)
    parser.add_argument("--results-output", type=Path, required=True)
    args = parser.parse_args()
    source_queue = json.loads(args.queue.read_text())
    mask = raw_replay_intervals if args.exact_replay_mask else replay_exclusions
    exclusions = mask(json.loads(args.replay_intervals.read_text()), source_queue["video"])
    queue, results = build_samples(source_queue, json.loads(args.results.read_text()),
                                   args.source, args.step_s,
                                   args.development_rallies, exclusions, queue_path=args.queue)
    for path, payload in ((args.queue_output, queue), (args.results_output, results)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    counts = {label: sum(row["decision"] == label for row in results["answers"].values())
              for label in ("active_play", "dead_ball")}
    print(json.dumps({"samples": len(queue["items"]), "split_s": queue["split_s"],
                      "excluded_replay_samples": queue["excluded_replay_samples"],
                      "labels": counts}, indent=2))


if __name__ == "__main__":
    main()
