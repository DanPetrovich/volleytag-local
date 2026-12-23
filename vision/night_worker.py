#!/usr/bin/env python3
"""A local queue for paired video-only reviews, with a sanity gate and resumable exports."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from export_paired_reel import export, extended_lock
import night_focus
import participation
import score_gaps
from night_reader import analyze, intervals, recover, read_part
from paired_review import (align, apply_recovery, digest, encode, freeze, local, read,
                           render, save_once, snapshot, summary as summarize, validate)

ROOT = Path("vision/runs")
QUEUE = ROOT / "night-queue"
BASE_HINTS = ("№51 в чёрной форме с зелёной полосой. Не путай с №5, №54 и №57. "
              "Определи стороны и строку табло по игре.")
ORANGE_HINT = ("В своей команде только №51 носит оранжевые кроссовки (могут выглядеть коралловыми "
               "или розовыми). Сверь ноги с формой и номером, отличай от №57. Веди игрока по "
               "движению, периодически сверяй обувь. Если стопы скрыты, это не исключает №51. "
               "При потере найди его заново по обуви и номеру. Один цвет не доказывает касание.")
DEFAULT = BASE_HINTS + " " + ORANGE_HINT
LINK = re.compile(r"https://(?:www\.)?(?:(?:vkvideo\.ru|vk\.com)/video-?[0-9]+_[0-9]+"
                  r"|(?:youtube\.com/(?:watch\?v=|live/)|youtu\.be/)[a-zA-Z0-9_-]{11})")


def atomic(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        f.write(encode(data)+"\n")
    os.replace(f.name, path)


def url(value):
    clean = value.strip().split("#")[0]
    if "youtube.com/watch?v=" in clean:
        clean = clean.split("&")[0]
    else:
        clean = clean.split("?")[0]
    if len(clean) > 160 or not LINK.fullmatch(clean):
        raise ValueError("Нужна прямая ссылка на видео VK или YouTube")
    return clean


def enqueue(source, title, hints=None, focus=False, *, orange=None, tracking=False, touch=False):
    # Explicit descriptions (including older forms) are complete by default.
    if orange is None:
        orange = hints is None
    if hints is None:
        hints = BASE_HINTS
    if not 1 <= len(title.strip()) <= 100 or not 1 <= len(hints.strip()) <= 450:
        raise ValueError("Проверь название и описание игрока")
    if orange and ORANGE_HINT not in hints:
        hints = hints.strip() + " " + ORANGE_HINT
    if isinstance(source, Path):
        if not source.is_file() or source.suffix.lower() != ".mp4":
            raise ValueError("Нет исходного MP4")
        source = local(source)
    else:
        source = url(source)
    QUEUE.mkdir(parents=True, exist_ok=True)
    for job in QUEUE.glob("*/job.json"):
        if read(job)["source"] == source:
            return job.parent
    name = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + os.urandom(4).hex()
    job = QUEUE/name
    job.mkdir()
    config = dict(source=source, title=title.strip(), hints=hints.strip(), focus=focus)
    if tracking:
        config["tracking"] = dict(orange=orange)
    if touch:
        config["touch"] = True
    atomic(job/"job.json", config)
    return job


def fetch(job, source):
    dest = job/"source.mp4"
    if not dest.exists():
        if source.startswith("https://"):
            if shutil.disk_usage(job).free < 16*1024**3:
                raise RuntimeError("Мало места для загрузки видео")
            subprocess.run(["yt-dlp", "--ignore-config", "--no-playlist", "--no-progress",
                            "--no-overwrites", "--max-filesize", "8G", "--socket-timeout", "25",
                            "-f", "bv*[ext=mp4][height<=1080][vcodec^=avc]+ba[ext=m4a]/"
                            "b[ext=mp4][height<=1080]/b[height<=1080]", "--merge-output-format",
                            "mp4", "--remux-video", "mp4", "-o", str(job/"input.%(ext)s"),
                            "--", url(source)], check=True, timeout=3600,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            (job/"input.mp4").rename(dest)
        else:
            p = Path(source)
            if local(p, ".mp4") != source:
                raise ValueError("invalid input")
            os.link(p, dest)
    return dest


def probe(video):
    info = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "format=duration:stream=width,height", "-of", "json", str(video)]))
    duration = float(info["format"]["duration"])
    stream = info["streams"][0]
    if not 30 <= duration <= 10800 or abs(stream["width"]/stream["height"]-16/9) > .05:
        raise ValueError("Нужна запись 16:9 длительностью от 30 секунд до трёх часов")
    return duration


def gate(a, b):
    """Measure common serves and at least one independently matching contact."""
    for side in (a, b):
        if side:
            validate(side)
    pairs = align(a, b, 3, "start")
    consistent = [(i,j) for i,j in pairs if a[i]["before"] == b[j]["before"]
                  and a[i]["after"] == b[j]["after"]]
    common = 0
    for i, j in consistent:
        left, right = a[i]["events"], b[j]["events"]
        for u, v in align(left, right, 2):
            if (left[u]["action"] == right[v]["action"] != "other"
                    and "likely" in (left[u]["status"], right[v]["status"])):
                common += 1
    passed = len(consistent) >= max(3, math.ceil(.75*max(len(a), len(b)))) and common >= 1
    return dict(passed=passed, aligned=len(consistent), contacts=common, sizes=[len(a),len(b)])


def join(parts, side, duration):
    rows = []
    issues = []
    for folder in parts:
        complete = folder/f"{side}-complete.json"
        data = read(complete if complete.exists() else folder/f"{side}.json")
        if complete.exists():
            issues.append(dict(side=side, reason="tail", time=data[-1]["start"]))
        if not isinstance(data, list):
            raise ValueError("invalid reader output")
        for r in data:
            validate([r])
            if r["end"] > duration+.5:
                raise ValueError("rally after end of recording")
            if rows and r["start"] < rows[-1]["end"]:
                last = rows[-1]
                if (r["set"] != last["set"] or abs(r["start"]-last["start"]) > 3 or
                        r["before"] != last["before"] or r["after"] != last["after"]):
                    raise ValueError(f"{side}: интервалы пересеклись у {r['start']}")
                # Both raw versions remain on disk. Flag the boundary for a human.
                issues.append(dict(side=side, reason="duplicate", time=r["start"]))
                if len(r["events"]) > len(last["events"]):
                    rows[-1] = r
                rows[-1]["review"] = True
                continue
            rows.append(r)
    return validate(rows), issues


def assemble(job, parts, duration):
    """The input digests pin even empty segments and both raw versions of duplicates."""
    dest = job/"morning"
    if dest.exists():
        snapshot(dest)
        return dest
    manifest = {str(f):digest(f) for p in parts for f in p.rglob("*.json")}
    issues = []
    out = []
    for side in ("a", "b"):
        rows, warnings = join(parts, side, duration)
        issues.extend(warnings)
        path = job/(side+"-joined.json")
        atomic(path, rows)
        out.append([path])
    if any(digest(Path(f)) != h for f,h in manifest.items()):
        raise RuntimeError("прогноз изменился при сборке")
    atomic(job/"parts.json", dict(checksums=manifest, issues=issues))
    freeze(job/"source.mp4", *out, dest)
    return dest


def publish(dest, title, replay=None, recovery=None):
    data, lock = snapshot(dest)
    video = dest/"highlights.mp4"
    if data["summary"]["union"]["rallies"] and not video.exists():
        export(dest, 1)
    if video.exists() and read(dest/"chapters.json")["lock"] != lock:
        raise ValueError("video lock mismatch")
    apply_recovery(data["rows"], recovery)
    summary = summarize(data["rows"])
    if (summary.get("recovery", {}).get("candidates") or
            replay and any(r["events"] for r in replay.values())):
        if not (dest/"extended.mp4").exists():
            export(dest, 1, replay, recovery)
        expected = extended_lock(lock, replay, recovery)
        if read(dest/"extended.json")["lock"] != expected:
            raise ValueError("supplemental video lock mismatch")
    if not (dest/"index.html").exists():
        render(dest, title, replay=replay, recovery=recovery)
    if replay:
        summary["replay"] = dict(checked=len(replay), found=sum(bool(p["events"]) for p in replay.values()))
    return summary


def shortlist(job, dest, config, *, verify=False, cached_only=False):
    """Review membership separately. Failures must not prevent the original export."""
    return participation.render(dest, config.get("hints") or DEFAULT,
                                job/"participation-cache", verify, cached_only)


def select_finished(name, verify=False, cached_only=False):
    if not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}", name):
        raise ValueError("invalid job")
    job = QUEUE/name
    with (QUEUE/"worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if read(job/"state.json")["state"] != "ready":
            raise ValueError("job not ready")
        dest = job/("recovered" if (job/"recovered/summary.json").exists() else "morning")
        return shortlist(job, dest, read(job/"job.json"),
                         verify=verify or cached_only, cached_only=cached_only)


def recover_finished(name):
    """Build a separate view of a ready job. Never reopen the original queue entry."""
    if not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}", name):
        raise ValueError("invalid job")
    job = QUEUE/name
    base, dest = job/"morning", job/"recovered"
    with (QUEUE/"worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read(job/"state.json")
        if state["state"] != "ready":
            raise ValueError("job not ready")
        if (dest/"summary.json").exists():
            return read(dest/"summary.json")
        if state["summary"].get("recovery"):
            return state["summary"]
        config = read(job/"job.json")
        replay = None
        if state["summary"].get("replay"):
            replay = night_focus.review(base, config["hints"], job/"focus", cached_only=True)
        checks = score_gaps.review(base, config["hints"], job/"score-gaps")
        if not checks:
            return state["summary"]
        dest.mkdir(exist_ok=True)
        for key in ("forecast.json", "forecast.sha256", "chapters.json", "highlights.mp4"):
            if not (base/key).exists():
                continue
            if (dest/key).exists():
                if not (dest/key).samefile(base/key):
                    raise ValueError("different original")
            else:
                os.link(base/key, dest/key)
        report = publish(dest, config["title"]+" · Проверка пропусков", replay, checks)
        if state["summary"].get("focus_error"):
            report["focus_error"] = True
        atomic(dest/"summary.json", report)
        return report


def run_tracking(job):
    """Keep the original report usable even if tracking dependencies or the reader fail."""
    try:
        subprocess.run([".venv-tracking/bin/python", "-u", "vision/night_tracking.py", job.name],
                       check=True, timeout=10800, env=dict(os.environ, YOLO_AUTOINSTALL="false"))
    except (OSError, subprocess.SubprocessError) as exc:
        atomic(job/"tracking-error.json", dict(error=type(exc).__name__))


def run_touch(job):
    """Isolate optional participation reads from the completed report."""
    import sys
    try:
        subprocess.run([sys.executable, "-u", "vision/night_touch.py", job.name],
                       check=True, timeout=7200)
    except (OSError, subprocess.SubprocessError) as exc:
        atomic(job/"touch-error.json", dict(error=type(exc).__name__))


def run_job(job):
    config = read(job/"job.json")
    def update(state, **kwargs):
        atomic(job/"state.json", dict(state=state, **kwargs))
    update("source")
    video = fetch(job, config["source"])
    duration = probe(video)
    sections = intervals(duration)
    key = [digest(video), config["hints"], sections]
    fingerprint = encode(key)
    marker = job/"input.json"
    if marker.exists() and encode(read(marker)) != fingerprint:
        raise ValueError("источник изменился, старые ответы не подходят")
    if not marker.exists():
        save_once(marker, fingerprint)
    # The same sheets and reads are used for pilot and final analysis.
    pilots = list(dict.fromkeys([len(sections)//2, len(sections)//4, 3*len(sections)//4]))
    update("pilot", count=len(sections))
    for i in pilots:
        folder = job/f"part-{i:03d}"
        read_part(video, folder, *sections[i], duration, config["hints"])
        recover(video, folder, duration, config["hints"])
        a, b = [read(folder/(s+"-complete.json")) if (folder/(s+"-complete.json")).exists()
                else read(folder/(s+".json")) for s in ("a","b")]
        result = gate(a, b)
        atomic(job/f"pilot-{i:03d}.json", result)
        if result["passed"]:
            break
    else:
        update("inspect")
        return
    update("review", count=len(sections))
    analyze(video, job, config["hints"], duration, 2)
    if digest(video) != key[0]:
        raise RuntimeError("запись изменилась во время просмотра")
    update("export")
    dest = assemble(job, [job/f"part-{i:03d}" for i in range(len(sections))], duration)
    update("gaps")
    checks = score_gaps.review(dest, config["hints"], job/"score-gaps")
    replay = None
    if config.get("focus"):
        update("focus")
        try:
            replay = night_focus.review(dest, config["hints"], job/"focus")
        except (ValueError, KeyError, TypeError, RuntimeError, OSError, subprocess.SubprocessError) as err:
            # A supplemental read must not block the base report.
            atomic(job/"focus-error.json", dict(error=type(err).__name__))
    update("export")
    summary = publish(dest, config["title"], replay, checks)
    if (job/"focus-error.json").exists() and not replay:
        summary["focus_error"] = True
    update("selection")
    try:
        summary["selection"] = shortlist(job, dest, config, verify=config.get("focus", False))
    except (ValueError, KeyError, TypeError, RuntimeError, OSError, subprocess.SubprocessError) as err:
        atomic(job/"selection-error.json", dict(error=type(err).__name__))
        summary["selection_error"] = True
    update("ready", summary=summary)
    if config.get("touch") and "selection" in summary:
        run_touch(job)
    if config.get("tracking") and "selection" in summary:
        run_tracking(job)


def drain(retry=None):
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE/"worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for config in sorted(QUEUE.glob("*/job.json")):
            job = config.parent
            if retry and job.name != retry:
                continue
            state = job/"state.json"
            if state.exists():
                status = read(state)["state"]
                if status == "ready" or (not retry and status in ("error","inspect")):
                    continue
            try:
                run_job(job)
            except Exception as exc:
                step = read(state)["state"] if state.exists() else "source"
                atomic(state, dict(state="error", step=step, error=type(exc).__name__))
                print(job.name, step, type(exc).__name__, flush=True)


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    add = commands.add_parser("queue")
    add.add_argument("source")
    add.add_argument("--title", required=True)
    appearance = add.add_mutually_exclusive_group()
    appearance.add_argument("--hints", help="Полное описание игрока вместо стандартного")
    appearance.add_argument("--no-orange", action="store_const", const=BASE_HINTS, dest="hints",
                            help="Для архивных игр без оранжевых кроссовок")
    add.add_argument("--focus", action="store_true")
    add.add_argument("--tracking", action="store_true", help="also create a tracked comparison")
    add.add_argument("--touch", action="store_true", help="compare two participation-only reads")
    run = commands.add_parser("run")
    run.add_argument("--retry")
    gaps = commands.add_parser("gaps")
    gaps.add_argument("job_id")
    select = commands.add_parser("selection")
    select.add_argument("job_id")
    select.add_argument("--verify", action="store_true")
    select.add_argument("--cached-only", action="store_true")
    args = cli.parse_args()
    if args.command == "queue":
        print(enqueue(args.source if args.source.startswith("https://") else Path(args.source),
                      args.title, args.hints, args.focus, tracking=args.tracking, touch=args.touch))
    elif args.command == "selection":
        print(encode(select_finished(args.job_id, args.verify, args.cached_only)))
    elif args.command == "gaps":
        print(encode(recover_finished(args.job_id)))
    else:
        drain(args.retry)


if __name__ == "__main__":
    main()
