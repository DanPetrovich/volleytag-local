"""Private, sparse player layouts around an activity change, using the local person detector."""

import subprocess
from pathlib import Path

from night_tracking import signature
from paired_review import digest, encode, number, read, save_once
from serve_reception import load_ball_model

WEIGHTS = Path("yolo11n.pt")


def extract(video, t, model):
    """Three views of preparation and three of the response, on a fixed end-line camera."""
    import numpy as np
    # Frames centred at -1.25, -.75, -.25, +.25, +.75, +1.25 s.
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-ss", str(round(t-1.5, 5)),
           "-t", "3", "-i", str(video), "-an", "-filter_threads", "1",
           "-vf", "fps=2,scale=800:450", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    raw = subprocess.check_output(cmd)
    if len(raw) != 6*450*800*3:
        raise ValueError("incomplete formation frames")
    images = np.frombuffer(raw, np.uint8).reshape((6, 450, 800, 3)).copy()
    images[:, 375:, :325] = 0  # score graphic
    results = model.predict(list(images), device="cpu", imgsz=800, classes=[0],
                            conf=.23, iou=.5, verbose=False, batch=6)
    if len(results) != 6:
        raise ValueError("incomplete layout predictions")
    return [[[round((l+r)*.4, 1), round(b*.8, 1), round((b-y)*.8, 1)] for l, y, r, b in
             result.boxes.xyxy.tolist()] for result in results]


class Layouts:
    def __init__(self, folder, only=False):
        self.folder = folder
        self.only = only
        self.model = None
        self.version = signature([digest(Path(__file__)), digest(WEIGHTS)])

    def scan(self, video, lock, t):
        if not number(t) or t < 1.5:
            raise ValueError("invalid layout clock")
        token = signature([self.version, lock, t])
        path = self.folder/f"layout-{token}.json"
        if path.is_symlink():
            raise ValueError("unexpected formation cache link")
        if not path.exists():
            if self.only:
                raise ValueError("missing formation observations")
            if self.model is None:
                self.model = load_ball_model(WEIGHTS)
            rows = extract(video, t, self.model)
            self.folder.mkdir(exist_ok=True, parents=True, mode=0o700)
            save_once(path, encode(dict(rows=rows, lock=signature([token, rows]))))
        obj = read(path)
        if obj["lock"] != signature([token, obj["rows"]]):
            raise ValueError("changed formation observations")
        return obj["rows"]
