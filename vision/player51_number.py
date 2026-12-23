"""Visual jersey reader for one team. Class order: unreadable, 51, 57, other number."""

from pathlib import Path

FORMAT = "volleytag.player51-jersey.v1"
LABELS = ("unknown", "51", "57", "other")
SIZE = (40, 36)


def patch(frame, box):
    """Sample the upper torso. Keep the centre of wide boxes with extended arms."""
    import cv2

    x, y, right, bottom = box
    height, width = frame.shape[:2]
    if not (0 <= x < right <= width and 0 <= y < bottom <= height):
        raise ValueError("invalid box for frame dimensions")
    h = bottom-y
    mid = (x+right)/2
    left, end = max(x, mid-h*.235), min(right, mid+h*.235)
    crop = frame[round(y+.095*h):round(y+.52*h), round(left):round(end)]
    if not crop.size:
        raise ValueError("empty torso patch")
    return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), SIZE, interpolation=cv2.INTER_AREA)


def network():
    import torch
    from torch import nn

    class Jersey(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            channels = 2
            for n in (12, 24, 48):
                layers.extend([nn.Conv2d(channels, n, 3, padding=1, bias=False),
                               nn.BatchNorm2d(n), nn.SiLU(),
                               nn.Conv2d(n, n, 3, padding=1, bias=False),
                               nn.BatchNorm2d(n), nn.SiLU(), nn.MaxPool2d(2)])
                channels = n
            self.features = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.Dropout(.15), nn.Linear(96, len(LABELS)))

        def forward(self, gray):
            local = nn.functional.avg_pool2d(gray, 7, stride=1, padding=3, count_include_pad=False)
            x = self.features(torch.cat(((gray-.4)*2, (gray-local)*4), dim=1))
            return self.head(torch.cat((x.amax((2, 3)), x.mean((2, 3))), dim=1))

    return Jersey()


def load_model(path):
    import torch

    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if checkpoint.get("schema") != FORMAT or checkpoint.get("labels") != LABELS:
        raise ValueError("expected player 51 jersey weights")
    model = network()
    model.load_state_dict(checkpoint["weights"], strict=True)
    return model.eval()


def predict(model, crops):
    import numpy as np
    import torch

    if not len(crops):
        return []
    x = np.asarray(crops)
    if x.dtype != np.uint8 or x.shape[1:] != (SIZE[1], SIZE[0]):
        raise ValueError("expected a batch of uint8 jersey patches")
    with torch.inference_mode():
        tensors = torch.from_numpy(x).unsqueeze(1).split(128)
        return torch.cat([model(t.float()/255.).softmax(1) for t in tensors]).tolist()


def read_frame(model, frame, group, direct):
    """Attach number scores without changing the source detections or shoe scores."""
    rows = group + ([direct] if direct else [])
    readings = predict(model, [patch(frame, c["box"]) for c in rows])
    tagged = [dict(c, number=v) for c, v in zip(rows, readings, strict=True)]
    return tagged[:len(group)], tagged[-1] if direct else None


def nearest(candidate, group, dt, affinity):
    """Decline a link if two different bodies are equally plausible."""
    from route_player51_temporal import iou

    ranked = sorted(((affinity(candidate, c, dt), c) for c in group),
                    key=lambda pair: -pair[0])
    if not ranked or ranked[0][0] < .45:
        return None
    score, best = ranked[0]
    for strength, other in ranked[1:]:
        if strength < score-.07:
            break
        if iou(best["box"], other["box"]) < .3:
            return None
    return best


def neighbours(times, groups, index, candidate, affinity):
    """At most one vote per frame. Stop at a gap, crossing or nonreciprocal match."""
    from route_player51_temporal import iou

    yield candidate
    for step in (-1, 1):
        previous, current = index, candidate
        for distance in (1, 2):
            j = index + step*distance
            if j < 0 or j >= len(times) or abs(times[j]-times[index]) > .65:
                break
            dt = abs(times[j]-times[previous])
            linked = nearest(current, groups[j], dt, affinity)
            if not linked:
                break
            back = nearest(linked, groups[previous], dt, affinity)
            if not back or iou(current["box"], back["box"]) < .3:
                break
            yield linked
            current, previous = linked, j


def evidence(path):
    numbers = sum(c["number"][1] >= .95 for c in path)
    others = sum(max(c["number"][2:]) >= .95 for c in path)
    shoes = sum(c["shoe"] >= .35 for c in path)
    support = sum(c["number"][1] >= .95 or c["shoe"] >= .35 for c in path)
    return numbers, others, shoes, support


def decide(times, groups, index, original, affinity):
    """Only strong local agreement can switch identities. Keep the original for review."""
    from route_player51_temporal import iou

    group = groups[index]
    incumbent = None
    if original:
        incumbent = max(group, key=lambda c: iou(original["box"], c["box"]), default=None)
        if incumbent and iou(incumbent["box"], original["box"]) < .3:
            incumbent = None
    current = incumbent or original
    path = (list(neighbours(times, groups, index, incumbent, affinity)) if incumbent
            else [dict(original, shoe=0.)] if original else [])
    n, other, shoes, _ = evidence(path)
    if original and original is not incumbent:
        n = max(n, int(original["number"][1] >= .95))
        other = max(other, int(max(original["number"][2:]) >= .95))
    if n or shoes >= 2:
        return original, "supported"
    alternatives = []
    for c in group:
        if current and iou(current["box"], c["box"]) >= .3:
            continue
        chain = list(neighbours(times, groups, index, c, affinity))
        votes, conflicts, feet, frames = evidence(chain)
        # Two readings can compensate for weak shoe evidence, but a shirt
        # alone may identify a substitute standing next to the court.
        footwear = feet or (votes >= 2 and max(x["shoe"] for x in chain) >= .05)
        if (votes and footwear and not conflicts and frames >= 2
                and (c["number"][1] >= .75 or c["shoe"] >= .35)):
            alternatives.append(c)
    if alternatives and all(iou(c["box"], alternatives[0]["box"]) >= .3 for c in alternatives):
        if not original or other or (not shoes and original["direct_confidence"] < .70):
            return max(alternatives, key=lambda c: c["number"][1]), "jersey"
    if original and not shoes:
        if other >= 2 or (other and original["direct_confidence"] < .45):
            return None, "different_number"
        if (original["direct_confidence"] < .18 and original["number"][1] < .5
                and max(c["shoe"] for c in path) < .05
                and original.get("source") != "generic"):
            return None, "unconfirmed"
    return original, "unchanged"
