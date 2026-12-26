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


def process(folder, cache, only, coverage=False):
    from detect_nonmatch_intervals import duration_seconds
    from night_tracking import original_views
    base, video, lock = verified_source(folder)
    source = replay(folder, base, video)
    views = original_views(folder, base) if coverage else None
    gaps = sweep(video, lock, source["rows"], duration_seconds(video), cache, only, coverage=coverage)
    if (verified_source(folder) != (base, video, lock) or replay(folder, base, video) != source
            or coverage and original_views(folder, base) != views):
        raise ValueError("changed review during scan")
    return pack(base["title"], video, lock, source, gaps, views=views)


def render(out, matches):
    local(out)
    if not matches or len({m["video_sha256"] for m in matches}) != len(matches):
        raise ValueError("expected distinct matches")
    template = (WEB/"recall.html").read_text(encoding="utf-8")
    page = [{key: m[key] for key in ("title", "video", "items")} for m in matches]
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    save_once(out/"report.json", encode(dict(review_only=True, matches=matches)))
    save_once(out/"index.html", template.replace("__RECALL__", encode(page)))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+", help="completed morning or recovered directories")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cached-only", action="store_true", help="require existing court and replay observations")
    parser.add_argument("--coverage", action="store_true",
                        help="also review sparse flight in pauses and visible contacts after a hidden serve")
    args = parser.parse_args()
    for path in (args.out, args.cache, *args.folders):
        local(path)
    if args.out.exists() or args.out.resolve() in (args.cache.resolve(), *args.cache.resolve().parents):
        parser.error("use a new output directory separate from the cache")
    matches = [process(f, args.cache, args.cached_only, args.coverage) for f in args.folders]
    render(args.out, matches)
    print(args.out/"index.html")
    for match in matches:
        reserve = [item for item in match["items"] if "id" not in item]
        print(len(match["timeline"]), "rallies,", len(match["extras"]), "additional suggestions,",
              len(reserve), "intervals,", round(sum(c["end"]-c["start"] for c in reserve), 1), "s")


if __name__ == "__main__":
    main()
