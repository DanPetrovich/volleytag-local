#!/usr/bin/env python3
"""Cut the union of two immutable forecasts into a local MP4, with one chapter per rally."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

from paired_review import WEB, add_replays, apply_recovery, encode, save_once, snapshot


def clock(t):
    cs = max(0, round(t*100))
    return f"{cs//360000}:{cs//6000%60:02}:{cs//100%60:02}.{cs%100:02}"


def chapters(rows):
    out, elapsed = [], 0
    for r in rows:
        if not r["slots"]:
            continue
        start = max(0, math.floor((r["start"]-1.6)*25))
        frames = math.ceil((r["end"]+1.6)*25) - start
        key = r["id"][1:]
        out.append(dict(index=int(key) if key.isdigit() else key, offset=start/25,
                        duration=frames/25, start=elapsed/25))
        elapsed += frames
    return out


def describe(slot, labels):
    def title(e):
        group = labels.get(e["action"], {})
        return (group.get("label", "Другое") + " · " + group.get(e["result"], "без оценки")
                + (" ?" if e.get("grade_status") == "check" or e.get("status") == "check" else ""))
    if slot.get("zoom"):
        return "Повтор   " + title(slot["zoom"])
    a, b = slot["a"], slot["b"]
    if not a or not b:
        return ("Только ИИ 1   " if a else "Только ИИ 2   ") + title(a or b)
    if title(a) == title(b):
        return title(a)
    return "ИИ 1   " + title(a) + "     /     ИИ 2   " + title(b)


def captions(r, chapter, labels, position):
    """ASS strings use only validated numbers, fixed text, and the project's grade vocabulary."""
    base, duration = chapter["offset"], chapter["duration"]
    src = r["a"] or r["b"]
    accent = "84CDFF" if r["flags"] else "87F4C3"
    line = ["[Script Info]", "ScriptType: v4.00+", "PlayResX: 1280", "PlayResY: 864",
            "ScaledBorderAndShadow: yes", "WrapStyle: 2", "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            "Style: Default,Arial,30,&H00FFF6F0,&H000000FF,&H001E140D,&H001E140D,-1,0,0,"
            "0,100,100,0,0,1,0,0,4,0,0,0,1", "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]

    def add(lo, hi, x, y, text, size=28, color="FFF5ED", style=""):
        line.append(f"Dialogue: 0,{clock(lo)},{clock(hi)},Default,,0,0,0,,"
                    f"{{\\pos({x},{y})\\fs{size}\\c&H{color}&{style}}}{text}")

    score = " → ".join("–".join(map(str, src[k])) for k in ("before", "after"))
    add(0, duration, 25, 36, "№51   /   VolleyTag", 30, "87F4C3")
    add(0, duration, 335, 36, f"Партия {src['set']}    ·    Розыгрыш №{chapter['index']}", 29)
    add(0, duration, 940, 36, score)
    add(0, duration, 25, 829, "СВЕРИТЬ" if r["flags"] else "СОВПАЛИ", 25, accent)
    add(0, duration, 1145, 829, position, 26)
    slots = r["slots"]
    times = [(s["a"] or s["b"] or s["zoom"])["time_s"]-base for s in slots]
    edges = [0] + [(a+b)/2 for a, b in zip(times, times[1:])] + [duration]
    for j, slot in enumerate(slots):
        text = describe(slot, labels)
        add(edges[j], edges[j+1], 212, 829, text, min(29, 1510//len(text)))
        e = slot["a"] if slot["a"] and slot["a"].get("x") is not None else slot["b"]
        if e and e.get("x") is not None:
            x, y = round(e["x"]/1.5), 72+round(e["y"]/1.5)
            add(times[j]-.23, times[j]+.23, x, y, "○", 240 if y < 365 else 326,
                accent, r"\an5\bord2\3c&H201409&")
    return "\n".join(line) + "\n"


def extended_lock(lock, replay, recovery):
    parts = [lock, replay]
    if recovery:
        parts.append(recovery)
    return hashlib.sha256(encode(parts).encode()).hexdigest()


def export(folder, jobs, replay=None, recovery=None):
    data, lock = snapshot(folder)
    video = Path(data["video"]).resolve()
    apply_recovery(data["rows"], recovery)
    if replay:
        add_replays(data["rows"], replay)
    if replay or recovery:
        lock = extended_lock(lock, replay, recovery)
    target = folder/("extended.mp4" if replay or recovery else "highlights.mp4")
    metadata = folder/("extended.json" if replay or recovery else "chapters.json")
    if target.exists() or metadata.exists():
        raise FileExistsError("a reel already exists")
    cuts = chapters(data["rows"])
    by_id = {r["id"]:r for r in data["rows"]}
    if not cuts:
        raise ValueError("no predicted contacts")
    labels = json.loads(subprocess.check_output(
        ["node", "-p", "JSON.stringify(require('./scouting.js').labels)"], cwd=WEB))
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)

        def ffmpeg(*args):
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-n", *args],
                           cwd=work, check=True)

        def build(index):
            ch = cuts[index]
            r = by_id["r"+str(ch["index"])]
            name = f"clip{index:03}"
            text = captions(r, ch, labels, f"{index+1} / {len(cuts)}")
            (work/(name+".ass")).write_text(text, encoding="utf-8")
            duration = str(ch["duration"])
            # Pad silent tail frames near EOF. PCM avoids AAC priming between cuts.
            ffmpeg("-threads", "3", "-ss", str(ch["offset"]), "-t", duration, "-i", str(video),
                   "-map", "0:v:0", "-map", "0:a:0?", "-filter_threads", "2",
                   "-vf", "fps=25,scale=1280:720:flags=bicubic,pad=1280:864:0:72:color=0x0b121d,"
                   f"tpad=stop_mode=clone:stop_duration=2,ass={name}.ass",
                   "-af", "aresample=48000:async=1:first_pts=0,apad", "-t", duration,
                   "-c:v", "libx264", "-threads", "3", "-preset", "veryfast", "-crf", "20",
                   "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", name+".mkv")
            return f"file '{name}.mkv'\nduration {duration}\n"

        with ThreadPoolExecutor(jobs) as pool:
            (work/"clips.txt").write_text("".join(pool.map(build, range(len(cuts)))))
        meta = [";FFMETADATA1"]
        for ch in cuts:
            meta.extend(["[CHAPTER]", "TIMEBASE=1/1000", f"START={round(ch['start']*1000)}",
                         f"END={round((ch['start']+ch['duration'])*1000)}", f"title=Розыгрыш №{ch['index']}"])
        (work/"chapters.txt").write_text("\n".join(meta)+"\n", encoding="utf-8")
        ffmpeg("-f", "concat", "-safe", "1", "-i", "clips.txt", "-i", "chapters.txt",
               "-map", "0:v:0", "-map", "0:a:0?", "-map_chapters", "1", "-map_metadata", "1",
               "-c:v", "copy", "-c:a", "aac", "-b:a", "112k", "-movflags", "+faststart", "out.mp4")
        (work/"out.mp4").rename(target)
        save_once(metadata, json.dumps(dict(lock=lock, chapters=cuts), indent=2))
    return len(cuts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=2, choices=(1, 2, 3, 4))
    args = parser.parse_args()
    print("Chapters:", export(args.folder, args.jobs))
