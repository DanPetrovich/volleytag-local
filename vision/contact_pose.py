"""Aligned full-limb poses, shoe and jersey readings for a short live-ball window."""

from pathlib import Path

import player51_number as number
import player51_shoe_net as shoe
from night_tracker import WEIGHTS
from night_tracking import signature
from paired_review import digest, encode, read, save_once
import swing_frames as court


def window(item, point):
    t = point["time_s"]
    lo, hi = court.interval(item)
    if not lo <= t <= hi:
        raise ValueError("contact outside rally")
    # Keep one grid across all body parts, including the frame nearest impact.
    return (max(lo, round(t-.82, 5)), min(hi, round(t+.86, 5)),
            min(court.WIDTH-640, max(0, round(point["x"])-320)),
            min(court.HEIGHT-640, max(0, round(point["y"])-280)))


def observe(video, limits, device, models):
    start, end, left, top = limits
    pose, target, jersey, shoes = models
    rows = []
    for batch in court.batches(video, start, end):
        crops = [f[top:top+640, left:left+640].copy() for f in batch]
        output = pose.predict(crops, imgsz=640, batch=len(batch), device=device,
                              conf=.14, verbose=False, classes=[0])
        wide = iter(target.predict(batch[::4], imgsz=800, rect=True, device=device,
                                   conf=.06, verbose=False, batch=len(batch[::4])))
        persons, numbers, feet = [], [], []
        for i, (frame, obj) in enumerate(zip(batch, output, strict=True)):
            direct = []
            if i % 4 == 0:
                hits = next(wide).boxes
                for box, q in zip(hits.xyxy.tolist(), hits.conf.tolist(), strict=True):
                    direct.append([[round(v, 2) for v in box], round(q, 4)])
            people = []
            for box, joints in zip(obj.boxes.xyxy.tolist(), obj.keypoints.data.tolist(), strict=True):
                a, b, c, d = box
                if c-a < 10 or d-b < 36:
                    continue
                clipped = ((a <= 2 and left > 0) or (c >= 638 and left+640 < court.WIDTH)
                           or (b <= 2 and top > 0) or (d >= 638 and top+640 < court.HEIGHT))
                rect = [round(v+(top if k % 2 else left), 2) for k, v in enumerate(box)]
                js = [[round(x+left, 2), round(y+top, 2), round(q, 4)] for x, y, q in joints[5:17]]
                person = dict(box=rect, joints=js, clipped=clipped)
                persons.append(person)
                people.append(person)
                numbers.append(number.patch(frame, rect))
                feet.append(shoe.patch(frame, rect))
            rows.append(dict(t=round(start+(len(rows)+.5)/court.RATE, 6), people=people, direct=direct))
        for person, probs, q in zip(persons, number.predict(jersey, numbers),
                                    shoe.predict(shoes, feet), strict=True):
            person.update(number=[round(p, 5) for p in probs], shoe=round(q, 5))
    if abs(len(rows)-(end-start)*court.RATE) > 2:
        raise ValueError("incomplete limb window")
    return rows


class LimbCache:
    def __init__(self, detector):
        self.detector = detector
        self.models = None
        self.version = signature([digest(Path(m.__file__)) for m in (court, number, shoe)]
                                 + [digest(Path(__file__)), digest(court.POSE), detector.device]
                                 + [digest(Path(WEIGHTS[i])) for i in (0, 2, 3)])

    def scan(self, video, lock, item, point):
        limits = window(item, point)
        token = signature([self.version, lock, *limits])
        path = self.detector.folder/("limbs-"+token+".json")
        if path.is_symlink():
            raise ValueError("unexpected link")
        if not path.exists():
            if self.detector.cached_only:
                raise ValueError("missing full limb observations")
            if self.models is None:
                pose = (self.detector.models[1] if self.detector.models
                        else court.load_ball_model(court.POSE))
                self.models = (pose, court.load_ball_model(WEIGHTS[0]), number.load_model(WEIGHTS[3]),
                               shoe.load_model(WEIGHTS[2]))
            rows = observe(video, limits, self.detector.device, self.models)
            save_once(path, encode(dict(rows=rows, lock=signature([token, rows]))))
        packet = read(path)
        if packet["lock"] != signature([token, packet["rows"]]):
            raise ValueError("changed full limb observations")
        return packet["rows"]
