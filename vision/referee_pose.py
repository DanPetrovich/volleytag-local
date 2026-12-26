"""Sample a calibrated, stationary first referee. No action, score or rally labels."""

import subprocess
from pathlib import Path

from night_tracking import signature
from paired_review import digest, encode, number, read, save_once
from receiver_pose import WEIGHTS, load_pose

RATE = 5
SIDE = 224


def crop(box):
    """Expand a normalized box around the seated official, including the outstretched arms."""
    if len(box) != 4 or not all(number(v) and 0 <= v <= 1 for v in box):
        raise ValueError("invalid referee box")
    l, t, r, b = box
    if not (.01 <= r-l <= .45 and .035 <= b-t <= .65):
        raise ValueError("expected one seated referee")
    x, y = (l+r)*640, (t+b)*360
    size = 2*round((b-t)*720*.92)
    return min(max(0, round(x-size/2)), 1280-size), min(max(0, round(y-size/2)), 720-size), size


def frames(video, box, lo, hi):
    import numpy as np
    x, y, width = crop(box)
    filters = (f"fps={RATE},scale=1280:720,crop={width}:{width}:{x}:{y}:exact=1,"
               f"scale={SIDE}:{SIDE}")
    command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-ss", str(lo),
               "-t", str(hi-lo), "-i", str(video), "-an", "-filter_threads", "1",
               "-vf", filters, "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    n = SIDE*SIDE*3
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        while chunk := process.stdout.read(24*n):
            if len(chunk) % n:
                raise ValueError("incomplete referee frame")
            yield list(np.frombuffer(chunk, np.uint8).reshape((-1, SIDE, SIDE, 3)))
        if process.wait():
            raise ValueError("cannot decode referee video")


def observe(video, box, lo, hi, model, device):
    output = []
    for batch in frames(video, box, lo, hi):
        poses = model.predict(batch, device=device, imgsz=SIDE, classes=[0],
                              conf=.14, verbose=False, batch=len(batch))
        for obj in poses:
            people = []
            for joints, q in zip(obj.keypoints.data.tolist(), obj.boxes.conf.tolist(), strict=True):
                people.append(dict(score=round(q, 4), joints=[
                    [round(x, 2), round(y, 2), round(p, 4)] for x, y, p in joints[:13]]))
            output.append(dict(t=round(lo+(len(output)+.5)/RATE, 5), people=people))
    if abs(len(output)-(hi-lo)*RATE) > 2:
        raise ValueError("incomplete referee interval")
    return output


class Observations:
    def __init__(self, folder, device="cpu", cached_only=False):
        self.folder = folder
        self.model = None
        self.device = device
        self.only = cached_only
        self.version = signature([digest(Path(__file__)), digest(WEIGHTS), device])

    def scan(self, video, lock, box, lo, hi):
        crop(box)
        if not (number(lo) and number(hi) and 0 <= lo < hi and hi-lo <= 120):
            raise ValueError("invalid referee scan interval")
        token = signature([self.version, lock, box, lo, hi])
        path = self.folder/f"referee-{token}.json"
        if path.is_symlink():
            raise ValueError("unexpected referee cache link")
        if not path.exists():
            if self.only:
                raise ValueError("missing referee observations")
            if self.model is None:
                self.model = load_pose()
            rows = observe(video, box, lo, hi, self.model, self.device)
            self.folder.mkdir(exist_ok=True, parents=True, mode=0o700)
            save_once(path, encode(dict(rows=rows, lock=signature([token, rows]))))
        obj = read(path)
        if obj["lock"] != signature([token, obj["rows"]]):
            raise ValueError("changed referee observations")
        return obj["rows"]
