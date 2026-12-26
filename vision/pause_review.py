"""An explicit, local review of full pause windows. Motion alone cannot clear one."""

from night_tracking import signature

REVIEWABLE = ("flight", "return", "reaction", "formation", "motion")


def template(matches):
    cards = []
    for match in matches:
        for clip in match["items"]:
            if "id" in clip or clip["reason"] not in REVIEWABLE:
                continue
            cards.append(dict(video=match["video"], start=clip["start"], end=clip["end"],
                              decision="unsure", context=False, note=""))
    return dict(source=signature(matches), cards=cards)


def checked(matches, packet):
    """Reject stale input as a whole. Only an explicit contextual idle decision can move a clip."""
    expected = template(matches)
    if (not isinstance(packet, dict) or packet.keys() != expected.keys()
            or packet["source"] != expected["source"] or not isinstance(packet["cards"], list)
            or len(packet["cards"]) != len(expected["cards"])):
        raise ValueError("pause review does not match this run")
    decisions = {}
    for orig, card in zip(expected["cards"], packet["cards"]):
        if (not isinstance(card, dict) or card.keys() != orig.keys()
                or any(card[k] != orig[k] for k in ("video", "start", "end"))
                or card["decision"] not in ("idle", "play", "unsure")
                or type(card["context"]) is not bool or not isinstance(card["note"], str)):
            raise ValueError("invalid pause review")
        if card["decision"] == "idle":
            if not card["context"] or not card["note"].strip():
                raise ValueError("check surrounding play and explain the pause")
            decisions[card["video"], card["start"], card["end"]] = card["note"].strip()

    result = []
    for match in matches:
        items = []
        for clip in match["items"]:
            note = decisions.get((match["video"], clip["start"], clip["end"]))
            if note and "id" not in clip and clip["reason"] in REVIEWABLE:
                clip = dict(clip, reviewed_idle=True, note=note)
            items.append(clip)
        result.append(dict(match, items=items))
    return result
