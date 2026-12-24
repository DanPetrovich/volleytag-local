"""Build a read-only continuous player for archived AI forecasts, without a journal."""

import argparse
import os
from pathlib import Path
import re
from urllib.parse import quote, unquote

from action_audit import load_forecast
from paired_review import RESULTS, WEB, encode, number, save_once
from personal_rallies import local


def positions(rows, cache, offset):
    """Display supported player locations only. Never change a predicted action."""
    from night_tracking import load_track
    samples = {}
    for row in rows:
        track = load_track(cache, row)
        for s in track["samples"]:
            if not s["box"] or not s.get("supported") or s.get("status") == "review_57":
                continue
            x, y, right, bottom = s["box"]
            stamp = round(s["t"] + offset, 3)
            samples[stamp] = [stamp, round((x+right)/2/track["width"], 5),
                              round(y/track["height"], 5), round((bottom-y)/track["height"], 5)]
    return sorted(samples.values())


def presentation(game):
    """Whitelist the fields needed by the player. Never embed votes, answers or audit references."""
    path = unquote(game["video"].removeprefix("/"))
    video = Path(path)
    if not video.is_file() or local(video, ".mp4") != path:
        raise ValueError("expected an existing private video")
    rows, seen, score = [], set(), None
    for r in game["rows"]:
        key, start, end = r["id"], r["start"], r["end"]
        if (not re.fullmatch(r"r\d+[a-z]?", key) or key in seen
                or type(r["set"]) is not int or r["set"] < 1
                or not number(start) or not number(end) or not 0 <= start < end
                or rows and (rows[-1]["end"] > start or rows[-1]["set"] > r["set"])):
            raise ValueError("invalid timeline")
        seen.add(key)
        events = []
        for e in r["proposals"]:
            t, action, result = e["time_s"], e["action"], e["result"]
            if (not number(t) or not max(0, start-1.6) <= t <= end+.9
                    or action not in RESULTS or result is not None and result not in RESULTS[action]
                    or any(type(e[k]) is not bool for k in ("reserve", "review", "pending", "uncertain"))):
                raise ValueError("invalid event")
            events.append(dict(t=t, action=action, result=result, reserve=e["reserve"],
                               review=e["review"], pending=e["pending"], uncertain=e["uncertain"],
                               note=e.get("note", "")))
        first = not rows or rows[-1]["set"] != r["set"]
        expected = [0, 0] if first else score
        gap = expected is not None and r.get("before") is not None and r["before"] != expected
        rows.append(dict(id=key, set=r["set"], start=start, end=end, gap=gap, events=events))
        score = r.get("after")
    if not rows:
        raise ValueError("no rallies")
    # Optional normalized [video time, horizontal centre, top, height] for a visual cue.
    tracks = game.get("tracks", [])
    for i, sample in enumerate(tracks):
        if (len(sample) != 4 or not all(number(x) for x in sample)
                or i and tracks[i-1][0] >= sample[0] or not all(0 <= x <= 1 for x in sample[1:])):
            raise ValueError("invalid tracking sample")
    return dict(title=game["title"], paired=game["paired"], video="/"+quote(path), rows=rows, tracks=tracks)


def build(games, dest):
    local(dest)
    if not games:
        raise ValueError("no games")
    data = encode([presentation(g) for g in games])
    template = (WEB/"match-playback.html").read_text(encoding="utf-8")
    page = template.replace("__SCOUTING__", (WEB/"scouting.js").read_text(encoding="utf-8"))
    page = page.replace("__PLAYER__", (WEB/"match-playback.js").read_text(encoding="utf-8"))
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    save_once(dest/"index.html", page.replace("__GAMES__", data))
    return dest/"index.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory with the sealed paired forecast")
    parser.add_argument("output", type=Path, help="new directory under vision/runs")
    parser.add_argument("--title", default="Матч")
    parser.add_argument("--tracker", metavar="HASH", help="use an existing tracker cache for this forecast")
    args = parser.parse_args()
    os.umask(0o077)
    game = load_forecast(args.folder)
    if args.tracker:
        from contact_evidence import movie_clock
        from night_contact import tracker_cache
        cache = tracker_cache(args.folder, args.tracker)
        local(cache)
        _, offset = movie_clock(Path(unquote(game["video"][1:])))
        game["tracks"] = positions(game["rows"], cache, offset)
    print(build([dict(game, title=args.title)], args.output))


if __name__ == "__main__":
    main()
