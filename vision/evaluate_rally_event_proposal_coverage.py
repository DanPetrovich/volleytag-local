#!/usr/bin/env python3
"""Measure recall-first rally boundary proposals on reviewed training clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


RULES = {
    "start": {
        "whistle": (-1.0, 9.0),
        "referee": (-3.0, 5.0),
        "motion": (-2.0, 6.0),
    },
    "end": {
        "scoreboard": (-10.0, 2.0),
        "referee": (-4.0, 4.0),
        "replay": (-10.0, 2.0),
        "motion": (-6.0, 2.0),
    },
}


def read(path: str) -> dict:
    return json.loads(Path(path).read_text())


def event_times(payload: dict, key: str) -> list[float]:
    return [float(row["time_s"]) for row in payload.get(key, [])]


def replay_starts(payload: dict, video: str) -> list[float]:
    if "sources" in payload:
        matches = [row for row in payload["sources"].values()
                   if row.get("video") == video]
        if len(matches) != 1:
            raise ValueError("could not resolve replay source")
        rows = matches[0].get("exclude_intervals", [])
    else:
        if payload.get("video") not in (None, video):
            raise ValueError("replay metadata belongs to another video")
        rows = payload.get("excluded_intervals", payload.get("exclude_intervals", []))
    return [float(row["start_s"]) for row in rows]


def proposal(time_s: float, offsets: tuple[float, float], signal: str,
             clip_start: float, clip_end: float) -> dict:
    return {
        "signal": signal,
        "anchor_s": time_s,
        "start_s": max(clip_start, time_s + offsets[0]),
        "end_s": min(clip_end, time_s + offsets[1]),
    }


def deduplicate(rows: list[dict], separation_s: float = 0.75) -> list[dict]:
    retained: list[dict] = []
    for row in sorted(rows, key=lambda value: value["anchor_s"]):
        if retained and row["signal"] == retained[-1]["signal"] and abs(
                row["anchor_s"] - retained[-1]["anchor_s"]) < separation_s:
            old = retained[-1]
            old["start_s"] = min(old["start_s"], row["start_s"])
            old["end_s"] = max(old["end_s"], row["end_s"])
            old["anchor_s"] = (old["anchor_s"] + row["anchor_s"]) / 2
        else:
            retained.append(dict(row))
    return retained


def match(truth: list[float], proposals: list[dict]) -> list[dict]:
    pairs = sorted(
        (abs(time_s - row["anchor_s"]), truth_index, proposal_index)
        for truth_index, time_s in enumerate(truth)
        for proposal_index, row in enumerate(proposals)
        if row["start_s"] <= time_s <= row["end_s"]
    )
    used_truth, used_proposals, matches = set(), set(), []
    for _, truth_index, proposal_index in pairs:
        if truth_index in used_truth or proposal_index in used_proposals:
            continue
        used_truth.add(truth_index)
        used_proposals.add(proposal_index)
        row = proposals[proposal_index]
        matches.append({
            "truth_s": truth[truth_index],
            "proposal_start_s": row["start_s"],
            "proposal_end_s": row["end_s"],
            "signal": row["signal"],
        })
    return matches


def covered_duration(rows: list[dict]) -> float:
    merged: list[list[float]] = []
    for row in sorted(rows, key=lambda value: value["start_s"]):
        start, end = float(row["start_s"]), float(row["end_s"])
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged)


def build_proposals(spec: dict, kind: str) -> list[dict]:
    queue = read(spec["queue"])
    clip_start, clip_end = float(queue["start_s"]), float(queue["end_s"])
    video = queue["video"]
    events: dict[str, list[float]] = {}
    if kind == "start":
        events["whistle"] = event_times(read(spec["whistles"]), "candidates")
    if kind == "end":
        events["scoreboard"] = event_times(read(spec["scoreboard"]), "events")
        events["replay"] = replay_starts(read(spec["replays"]), video)
    referee = read(spec["referee"])
    referee_label = ("serve_authorization" if kind == "start"
                     else "rally_end_team_to_serve")
    events["referee"] = [float(row["time_s"])
                         for row in referee.get("raw_candidates", [])
                         if row.get("predicted_label") == referee_label]
    events["motion"] = event_times(read(spec["motion"]), "items")
    rows = []
    for signal, times in events.items():
        rows.extend(proposal(time_s, RULES[kind][signal], signal, clip_start, clip_end)
                    for time_s in times if clip_start <= time_s <= clip_end)
    return deduplicate(rows)


def evaluate_source(spec: dict) -> dict:
    queue, results = read(spec["queue"]), read(spec["results"])
    if queue.get("frozen_tests_used") or results.get("frozen_tests_used"):
        raise ValueError("frozen evaluation source cannot enter proposal sanity")
    duration_s = float(queue["end_s"]) - float(queue["start_s"])
    output = {"name": spec["name"], "rallies": len(results["rallies"])}
    for kind, key in (("start", "start_s"), ("end", "end_s")):
        truth = [float(row[key]) for row in results["rallies"]]
        proposals = build_proposals(spec, kind)
        matches = match(truth, proposals)
        output[kind] = {
            "truth": len(truth),
            "proposals": len(proposals),
            "matches": len(matches),
            "recall": len(matches) / max(len(truth), 1),
            "proposals_per_minute": len(proposals) / max(duration_s / 60, 1e-8),
            "temporal_coverage": covered_duration(proposals) / max(duration_s, 1e-8),
            "signals": {signal: sum(row["signal"] == signal for row in proposals)
                        for signal in RULES[kind]},
            "details": matches,
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    sources = [evaluate_source(spec) for spec in config["sources"]]
    macro = {
        kind: sum(row[kind]["recall"] for row in sources) / len(sources)
        for kind in ("start", "end")
    }
    minimum = {
        kind: min(row[kind]["recall"] for row in sources)
        for kind in ("start", "end")
    }
    criterion = config["criterion"]
    passed = (all(macro[kind] >= criterion["minimum_macro_recall"]
                  for kind in ("start", "end"))
              and all(minimum[kind] >= criterion["minimum_source_recall"]
                      for kind in ("start", "end")))
    report = {
        "schema_version": 1,
        "kind": "volleytag.rally-event-proposal-coverage",
        "frozen_tests_used": False,
        "rules": RULES,
        "criterion": criterion,
        "macro_recall": macro,
        "minimum_source_recall": minimum,
        "passed": passed,
        "sources": sources,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "macro_recall": macro,
        "minimum_source_recall": minimum,
        "passed": passed,
        "sources": [{"name": row["name"], "start": row["start"],
                     "end": row["end"]} for row in sources],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
