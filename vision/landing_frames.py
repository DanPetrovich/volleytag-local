"""Score jerseys and shoes in sparse full-court boxes on the existing pose clock."""

from pathlib import Path

from contact_pose import window
from night_tracker import WEIGHTS
from night_tracking import signature
from paired_review import digest, encode, read, save_once
import player51_number as number
import player51_shoe_net as shoe
from swing_frames import RATE, batches


def observe(video, limits, frames, readers):
    start, end = limits[:2]
    result = []
    for batch in batches(video, start, end):
        numbers, shoes, selected = [], [], []
        for image in batch:
            i = len(result)
            if i >= len(frames) or abs(frames[i]["t"]-start-(i+.5)/RATE) > .00001:
                raise ValueError("misaligned court and landing frames")
            players = []
            for box, score in frames[i]["direct"]:
                if score < .45 or box[3]-box[1] < 36 or box[2]-box[0] < 10:
                    continue
                numbers.append(number.patch(image, box))
                shoes.append(shoe.patch(image, box))
                person = dict(box=box, score=score)
                selected.append(person)
                players.append(person)
            result.append(players)
        for person, probs, value in zip(selected, number.predict(readers[0], numbers),
                                        shoe.predict(readers[1], shoes), strict=True):
            person.update(number=[round(p, 5) for p in probs], shoe=round(value, 5))
    if len(result) != len(frames):
        raise ValueError("incomplete landing frames")
    return result


class CourtReadings:
    def __init__(self, limbs):
        self.limbs = limbs
        self.readers = None
        self.version = signature([limbs.version, digest(Path(__file__))])

    def scan(self, video, lock, item, point, frames):
        detector = self.limbs.detector
        limits = window(item, point)
        rows = [(r["t"], r["direct"]) for r in frames]
        token = signature([self.version, lock, limits, rows])
        path = detector.folder/("landing-"+token+".json")
        if path.is_symlink():
            raise ValueError("unexpected link")
        if not path.exists():
            if detector.cached_only:
                raise ValueError("missing landing observations")
            if self.readers is None:
                self.readers = (self.limbs.models[2:] if self.limbs.models else
                                (number.load_model(WEIGHTS[3]), shoe.load_model(WEIGHTS[2])))
            values = observe(video, limits, frames, self.readers)
            save_once(path, encode(dict(values=values, lock=signature([token, values]))))
        packet = read(path)
        if packet["lock"] != signature([token, packet["values"]]):
            raise ValueError("changed landing observations")
        return packet["values"]
