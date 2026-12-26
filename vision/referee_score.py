"""Identify the changed row of the two-line broadcast scoreboard, without inferring a scorer."""

import subprocess
from pathlib import Path

from night_tracking import signature
from paired_review import digest, encode, number, read, save_once
from referee_pose import RATE

WIDTH, HEIGHT = 46, 84


def masks(image):
    import numpy as np
    # Reject missing or fading overlays. This layout uses a purple background and white digits.
    lo, hi = image.min(axis=2), image.max(axis=2)
    purple = (image[:, :, 0].astype(int)-image[:, :, 1] > 45) & (image[:, :, 2] > 45)
    white = (lo > 136) & (hi-lo < 92) & (hi > 164)
    rows = []
    for digits, color in zip(np.vsplit(white, 2), np.vsplit(purple, 2)):
        if color.mean() < .52 or not 30 <= digits.sum() <= 370:
            return None
        rows.append(np.packbits(digits).tobytes().hex())
    return rows


def sample(video, lo, hi):
    import numpy as np
    command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-ss", str(lo),
               "-t", str(hi-lo), "-i", str(video), "-an", "-filter_threads", "1",
               "-vf", f"fps={RATE},scale=1280:720,crop={WIDTH}:{HEIGHT}:456:606",
               "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    raw = subprocess.check_output(command)
    frames = np.frombuffer(raw, np.uint8).reshape((-1, HEIGHT, WIDTH, 3))
    if abs(len(frames)-(hi-lo)*RATE) > 2:
        raise ValueError("incomplete scoreboard")
    return [dict(t=round(lo+(i+.5)/RATE, 5), rows=masks(f)) for i, f in enumerate(frames)]


def observe(video, lock, lo, hi, folder, only=False):
    if not (number(lo) and number(hi) and 0 <= lo < hi and hi-lo <= 120):
        raise ValueError("invalid score interval")
    token = signature([digest(Path(__file__)), RATE, lock, lo, hi])
    path = folder/f"digits-{token}.json"
    if path.is_symlink():
        raise ValueError("unexpected score cache link")
    if not path.exists():
        if only:
            raise ValueError("missing scoreboard observations")
        rows = sample(video, lo, hi)
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        save_once(path, encode(dict(rows=rows, lock=signature([token, rows]))))
    packet = read(path)
    if signature([token, packet["rows"]]) != packet["lock"]:
        raise ValueError("changed scoreboard observations")
    return packet["rows"]


def changes(frames):
    """Require two stable digits on each side and a change to exactly one row."""
    from statistics import median
    events = []
    series = [tuple(int(h, 16) for h in row["rows"]) if row["rows"] else None for row in frames]
    for i in range(4, len(series)-3):
        t = frames[i]["t"]
        if frames[i+3]["t"]-frames[i-4]["t"] > 1.5 or (events and t-events[-1]["t"] < 2):
            continue
        if not all(series[i-4:i+4]):
            continue
        difference = []
        for digits in zip(*series[i-4:i+4]):
            pre, post = digits[:3], digits[-3:]
            stable = max((x ^ y).bit_count() for group in (pre, post) for x in group for y in group)
            if stable > 32:
                break
            difference.append(median((x ^ y).bit_count() for x in pre for y in post))
        if len(difference) == 2 and max(difference) >= 44 and min(difference) <= 23:
            events.append(dict(t=t, row="top" if difference[0] > difference[1] else "bottom"))
    return events
