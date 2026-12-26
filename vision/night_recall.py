"""Build a private, read-only recall comparison from one or more completed night jobs."""

import argparse
import os
from pathlib import Path
from urllib.parse import quote

from night_touch import checks, supplement
from night_tracking import disputed, signature, verified_source
from paired_review import WEB, digest, encode, local, read, save_once
from rally_recall import playlist, sweep


def replay(folder, source, video):
    """Regenerate the two-reader baseline from the signed cache, never call a model."""
    from night_worker import DEFAULT
    hints = read(folder.parent/"job.json").get("hints", DEFAULT)
    pending = [row for row in source["rows"] if disputed(row)]
    answers = checks(pending, video, hints, folder/"touch-checks", source["lock"], cached_only=True)
    return supplement(source, answers)


def pack(title, video, lock, source, gaps, *, views=None):
    rows = source["rows"]
    if views is None:
        picks = playlist(rows, gaps)
    else:
        from rally_coverage import coverage_playlist
        picks = coverage_playlist(rows, gaps, views)
    timeline = [{k: r[k] for k in ("id", "set", "start", "end", "decision")} for r in rows]
    return dict(title=title, video="/"+quote(local(video, ".mp4")), video_sha256=lock,
                source=signature([source["lock"], rows]), timeline=timeline, gaps=gaps,
                **picks)


def process(folder, cache, only, coverage=False, short_play=False, formation=False, motion_audit=False):
    from detect_nonmatch_intervals import duration_seconds
    from night_tracking import original_views
    base, video, lock = verified_source(folder)
    source = replay(folder, base, video)
    coverage = coverage or short_play or formation or motion_audit
    views = original_views(folder, base) if coverage else None
    gaps = sweep(video, lock, source["rows"], duration_seconds(video), cache, only,
                 coverage=coverage, short_play=short_play, formation=formation, motion_audit=motion_audit)
    if (verified_source(folder) != (base, video, lock) or replay(folder, base, video) != source
            or coverage and original_views(folder, base) != views):
        raise ValueError("changed review during scan")
    return pack(base["title"], video, lock, source, gaps, views=views)


def render(out, matches, *, short_play=False, review=None):
    from pause_review import checked, template as pause_template
    local(out)
    if not matches or len({m["video_sha256"] for m in matches}) != len(matches):
        raise ValueError("expected distinct matches")
    if review is not None:
        if not short_play:
            raise ValueError("pause decisions require short play search")
        matches = checked(matches, review)
    template = (WEB/"recall.html").read_text(encoding="utf-8")
    page = [{key: m[key] for key in ("title", "video", "items")} for m in matches]
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    if short_play:
        save_once(out/"pause-review.json", encode(review if review is not None else pause_template(matches)))
    save_once(out/"report.json", encode(dict(review_only=True, matches=matches)))
    save_once(out/"index.html", template.replace("__RECALL__", encode(page)))
    return matches


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+", help="completed morning or recovered directories")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cached-only", action="store_true", help="require all observations in cache")
    parser.add_argument("--coverage", action="store_true",
                        help="also review sparse flight in pauses and visible contacts after a hidden serve")
    parser.add_argument("--short-play", action="store_true",
                        help="include coverage and flag possible ball returns for review")
    parser.add_argument("--formation", action="store_true",
                        help="include short play and look for team movement with a local person detector")
    parser.add_argument("--motion-audit", action="store_true",
                        help="include formation and review even motion rises without a confirmed layout")
    parser.add_argument("--checked-pauses", type=Path, help="local visual decisions for this exact search")
    args = parser.parse_args()
    args.short_play = args.short_play or args.formation or args.motion_audit
    if args.checked_pauses:
        if not args.short_play:
            parser.error("--checked-pauses requires --short-play")
        local(args.checked_pauses, ".json")
    for path in (args.out, args.cache, *args.folders):
        local(path)
    if args.out.exists() or args.out.resolve() in (args.cache.resolve(), *args.cache.resolve().parents):
        parser.error("use a new output directory separate from the cache")
    matches = [process(f, args.cache, args.cached_only, args.coverage, args.short_play,
                       args.formation, args.motion_audit) for f in args.folders]
    review = read(args.checked_pauses) if args.checked_pauses else None
    if args.checked_pauses and not isinstance(review, dict):
        parser.error("invalid pause review file")
    matches = render(args.out, matches, short_play=args.short_play, review=review)
    print(args.out/"index.html")
    for match in matches:
        pauses = [item for item in match["items"] if "id" not in item and not item.get("reviewed_idle")]
        reserve = [item for item in match["items"] if item.get("reviewed_idle")]
        print(len(match["timeline"]), "rallies,", len(match["extras"]), "additional suggestions,",
              len(pauses), "intervals,", round(sum(c["end"]-c["start"] for c in pauses), 1), "s")
        if args.short_play:
            print(len(reserve), "in reserve,", round(sum(c["end"]-c["start"] for c in reserve), 1), "s")


if __name__ == "__main__":
    main()
