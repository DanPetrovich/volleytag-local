"""Read local appearance on previously cached high-resolution arm tracks."""

from pathlib import Path

from night_tracking import signature
from paired_review import digest, encode, read, save_once
import player51_number as number
import player51_shoe_net as shoe
from night_tracker import WEIGHTS
from swing_detail import CROP, region
from swing_frames import RATE, batches, interval


def score(video, item, point, poses, models):
    lo, hi = interval(item)
    start, end = max(lo, round(point["time_s"]-.42, 4)), min(hi, round(point["time_s"]+.46, 4))
    left, top = region(point)
    result = []
    for batch in batches(video, start, end):
        people, numbers, shoes = [], [], []
        for image in batch:
            index = len(result)
            if index >= len(poses) or abs(poses[index]["t"]-start-(index+.5)/RATE) > .00001:
                raise ValueError("arm and appearance clocks differ")
            row = []
            for person in poses[index]["people"]:
                a, b, c, d = box = person["box"]
                if min(c-a, d-b) < 10:
                    row.append(None)
                    continue
                clipped = min(a-left, b-top, left+CROP-c, top+CROP-d) < 2
                numbers.append(number.patch(image, box))
                shoes.append(shoe.patch(image, box))
                entry = dict(clipped=clipped)
                people.append(entry)
                row.append(entry)
            result.append(row)
        for entry, ns, s in zip(people, number.predict(models[0], numbers),
                                shoe.predict(models[1], shoes), strict=True):
            entry.update(number=[round(q, 5) for q in ns], shoe=round(s, 5))
    if len(result) != len(poses):
        raise ValueError("incomplete appearance window")
    return result


class ZoomCache:
    def __init__(self, limbs):
        self.limbs = limbs
        self.models = None
        self.version = signature([limbs.version, digest(Path(__file__))])

    def scan(self, video, lock, item, point, poses, wide):
        detector = self.limbs.detector
        token = signature([self.version, lock, interval(item), region(point), point["time_s"], poses])
        path = detector.folder/("appearance-"+token+".json")
        if path.is_symlink():
            raise ValueError("unexpected link")
        if not path.exists():
            if detector.cached_only:
                raise ValueError("missing appearance observations")
            if self.models is None:
                self.models = (self.limbs.models[2:] if self.limbs.models else
                               (number.load_model(WEIGHTS[3]), shoe.load_model(WEIGHTS[2])))
            values = score(video, item, point, poses, self.models)
            save_once(path, encode(dict(values=values, lock=signature([token, values]))))
        packet = read(path)
        if packet["lock"] != signature([token, packet["values"]]):
            raise ValueError("changed appearance observations")
        rows = []
        used = set()
        for frame, values in zip(poses, packet["values"], strict=True):
            people = [dict(p, **s) for p, s in zip(frame["people"], values, strict=True) if s]
            # Transfer sparse detector boxes only between aligned source frames.
            direct = []
            if wide:
                match = min(wide, key=lambda r: abs(r["t"]-frame["t"]))
                if abs(match["t"]-frame["t"]) <= .01 and match["t"] not in used:
                    direct = match["direct"]
                    used.add(match["t"])
            rows.append(dict(t=frame["t"], people=people, direct=direct))
        return rows
