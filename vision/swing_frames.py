"""Dense court observations on the source timeline. No access to grades or journals."""

from pathlib import Path
import subprocess

from night_tracking import signature
from paired_review import digest, encode, number, read, save_once
from receiver_pose import WEIGHTS as POSE
from serve_reception import WIDTH, HEIGHT, load_ball_model

BALL = Path("vision/models/ball-detector-v1-best.pt")
RATE = 25


def interval(item):
    t, lo, hi = (item[k] for k in ("time_s", "start", "end"))
    if not all(map(number, (t, lo, hi))) or not 0 <= lo < hi:
        raise ValueError("invalid court interval")
    return max(lo, round(t-2.26, 4)), min(hi, round(t+4.54, 4))


def batches(video, start, end):
    """Seek by time, not frame index. Use the same sampling grid for both detectors."""
    import numpy as np
    command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-ss", str(start),
               "-t", str(end-start), "-i", str(video), "-an", "-filter_threads", "1",
               "-vf", f"fps={RATE},scale={WIDTH}:{HEIGHT}", "-pix_fmt", "bgr24",
               "-f", "rawvideo", "-"]
    size = WIDTH*HEIGHT*3
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        while chunk := process.stdout.read(8*size):
            if len(chunk) % size:
                raise ValueError("incomplete frame")
            yield list(np.frombuffer(chunk, np.uint8).reshape((-1, HEIGHT, WIDTH, 3)))
        if process.wait():
            raise ValueError("cannot decode court video")


def detect(batch, model, device, pose):
    return model.predict(batch, device=device, imgsz=736 if pose else 896, rect=True,
                         conf=.18 if pose else .045, batch=len(batch), verbose=False, classes=[0])


def observations(video, start, end, models, device):
    records = []
    for batch in batches(video, start, end):
        balls = detect(batch, models[0], device, False)
        people = iter(detect(batch[::2], models[1], device, True))
        for i, obj in enumerate(balls):
            candidates = [[round(x, 2), round(y, 2), round(q, 4), round((w+h)/2, 2)]
                          for (x, y, w, h), q in zip(obj.boxes.xywh.tolist(), obj.boxes.conf.tolist(), strict=True)
                          if 5 <= (w+h)/2 <= 52]
            bodies = []
            poses = next(people) if i % 2 == 0 else None
            pairs = zip(poses.boxes.xyxy.tolist(), poses.keypoints.data.tolist(), strict=True) if poses is not None else ()
            for box, marks in pairs:
                joints = [[round(x, 2), round(y, 2), round(q, 4)] for x, y, q in marks[5:13]]
                bodies.append(dict(box=[round(v, 2) for v in box], joints=joints))
            records.append(dict(t=round(start+(len(records)+.5)/RATE, 5), balls=candidates, people=bodies))
    if abs(len(records)-(end-start)*RATE) > 2:
        raise ValueError("incomplete court interval")
    return records


class Detector:
    def __init__(self, folder, device="cpu", cached_only=False):
        self.folder, self.device, self.cached_only = folder, device, cached_only
        self.version = signature([digest(Path(__file__)), digest(BALL), digest(POSE), device])
        self.models = None

    def scan(self, video, video_lock, item):
        start, end = interval(item)
        if end-start < .4:
            return []
        token = signature([self.version, video_lock, start, end])
        path = self.folder/(token+".json")
        if path.is_symlink():
            raise ValueError("unexpected link")
        if not path.exists():
            if self.cached_only:
                raise ValueError("missing court observations")
            if self.models is None:
                self.models = load_ball_model(BALL), load_ball_model(POSE)
            frames = observations(video, start, end, self.models, self.device)
            save_once(path, encode(dict(frames=frames, lock=signature([token, frames]))))
        packet = read(path)
        if packet["lock"] != signature([token, packet["frames"]]):
            raise ValueError("changed court observations")
        return packet["frames"]
