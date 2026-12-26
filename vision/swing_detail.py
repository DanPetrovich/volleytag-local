"""Second pass at full temporal resolution on a compact area around a ball turn."""

from pathlib import Path

from night_tracking import signature
from paired_review import digest, encode, read, save_once
from serve_reception import HEIGHT, WIDTH, load_ball_model
from swing_frames import POSE, RATE, batches, interval

CROP = 448


def region(point):
    left = min(WIDTH-CROP, max(0, round(point["x"]-.5*CROP)))
    top = min(HEIGHT-CROP, max(0, round(point["y"]-.25*CROP)))
    return left, top


def decode(video, start, end, left, top, model, device):
    poses = []
    for batch in batches(video, start, end):
        crops = [f[top:top+CROP, left:left+CROP].copy() for f in batch]
        predictions = model.predict(crops, imgsz=640, batch=len(batch), device=device,
                                    conf=.13, verbose=False, classes=[0])
        for obj in predictions:
            people = []
            for box, js in zip(obj.boxes.xyxy.tolist(), obj.keypoints.data.tolist(), strict=True):
                rect = [round(v+(top if i % 2 else left), 2) for i, v in enumerate(box)]
                if rect[3] >= top+CROP-2 and top+CROP != HEIGHT:
                    continue
                joints = [[round(x+left, 2), round(y+top, 2), round(q, 4)] for x, y, q in js[5:13]]
                people.append(dict(box=rect, joints=joints))
            poses.append(dict(t=round(start+(len(poses)+.5)/RATE, 5), people=people))
    return poses


class Detail:
    def __init__(self, detector):
        self.detector = detector
        self.version = signature([digest(Path(__file__)), detector.version])
        self.model = None

    def scan(self, video, lock, item, point):
        lo, hi = interval(item)
        stamp = point["time_s"]
        start, end = max(lo, round(stamp-.42, 4)), min(hi, round(stamp+.46, 4))
        left, top = region(point)
        token = signature([self.version, lock, start, end, left, top])
        path = self.detector.folder/(token+".json")
        if path.is_symlink():
            raise ValueError("unexpected link")
        if not path.exists():
            if self.detector.cached_only:
                raise ValueError("missing detail poses")
            if self.model is None:
                self.model = self.detector.models[1] if self.detector.models else load_ball_model(POSE)
            poses = decode(video, start, end, left, top, self.model, self.detector.device)
            if abs(len(poses)-(end-start)*RATE) > 2:
                raise ValueError("incomplete pose interval")
            save_once(path, encode(dict(poses=poses, lock=signature([token, poses]))))
        packet = read(path)
        if packet["lock"] != signature([token, packet["poses"]]):
            raise ValueError("changed detail poses")
        return packet["poses"]
