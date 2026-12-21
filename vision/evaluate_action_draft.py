#!/usr/bin/env python3
"""Compare a sealed draft with timed first-set contacts, keeping unpaired calls separate."""
import argparse
from collections import Counter
import json
from pathlib import Path

from action_draft import RESULTS, check_event
import contact_timing
from evaluate_rally_end_timestamps import ordered_matches
import personal_rallies as pr


def compare(draft, timing, answers, backup):
    """Match only by time. A partial journal cannot certify unmatched suggestions as errors."""
    if (draft.get("kind") != "volleytag.action-draft" or draft.get("schema_version") != 1
            or draft.get("confirmed") is not False or draft.get("set") != 1
            or draft.get("player") != 51 or backup.get("player") != 51
            or any(data.get("frozen_tests_used") or data.get("split") not in (None, "train", "calibration")
                   for data in (draft, timing, backup))):
        raise ValueError("use a first-set draft and development labels for player 51")
    video = draft["video"]
    pr.check_video(video)
    contact_timing.report(timing, answers)
    sources = [c for c in timing["clips"] if c["video"] == video]
    if len(sources) != 1:
        raise ValueError("missing or duplicate timing clip")
    clip = sources[0]
    logged = {e["id"]: e for e in backup["events"]}
    if len(logged) != len(backup["events"]):
        raise ValueError("duplicate event ID")
    reference, omitted = {}, Counter()
    for row in timing["items"]:
        if row["video"] != video or row.get("input_source") == "visual_check":
            continue
        mark = logged.get(row["event_id"])
        if (not mark or mark.get("player", 51) != 51 or str(mark["set"]) != "1"
                or mark["timestamp"] != row["approx_time_s"] or mark["action"] != row["action"]
                or mark["result"] not in RESULTS.get(mark["action"], ())):
            raise ValueError("journal does not match timing queue")
        answer = answers[row["id"]]
        if answer["decision"] != "contact":
            omitted[answer["decision"]] += 1
            continue
        t = answer["exact_contact_time_s"]
        if t in reference or not clip["start_s"] <= t < clip["end_s"]:
            raise ValueError("duplicate or out-of-clip reference")
        reference[t] = mark
    predicted = {}
    for card in draft["items"]:
        if card["id"] != pr.item(video, card["start_s"], card["end_s"])["id"]:
            raise ValueError("stale draft")
        for event in card["events"]:
            t = check_event(event, card)["time_s"]
            if t in predicted or not clip["start_s"] <= t < clip["end_s"]:
                raise ValueError("duplicate or out-of-clip prediction")
            predicted[t] = event
    pairs = ordered_matches(list(predicted), list(reference), .5)
    grades = [(predicted[t], reference[u]) for t, u in pairs]
    same = [(p, r) for p, r in grades if p["action"] == r["action"]]
    rated = [(p, r) for p, r in same if p["result"] == r["result"]]
    return dict(timed=len(reference), omitted=dict(omitted), proposed=len(predicted),
                matched=len(pairs), same_action=len(same), same_result=len(rated),
                likely_matched=sum(p["status"] == "likely" for p, _ in grades),
                likely_correct=sum(p["status"] == "likely" for p, _ in rated),
                unmatched_proposals=len(predicted) - len(pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("draft", "timing", "answers", "backup"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    for path in vars(args).values():
        pr.local(path, ".json")
    result = compare(pr.read(args.draft), pr.read(args.timing),
                     contact_timing.read_answers(args.timing, args.answers), pr.read(args.backup))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
