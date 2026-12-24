"""Read the number on neighbouring poses without recomputing keypoints."""

from pathlib import Path

import player51_number as jersey
from serve_reception import HEIGHT, WIDTH

WEIGHTS = Path("vision/models/player51-number-v1.pt")


def load():
    import torch

    torch.set_num_threads(3)
    return jersey.load_model(WEIGHTS)


def numbers(reader, poses, model):
    """Match every crop to its original decoded frame. Small partial bodies get no vote."""
    if not poses:
        return []
    cap = reader.capture
    w, h = int(cap.get(3)), int(cap.get(4))
    indices = [round((frame["t"]-reader.offset)*reader.fps) for frame in poses]
    if (indices[0] < 0 or indices[-1] >= cap.get(7) or not cap.set(1, indices[0])
            or abs(cap.get(1)-indices[0]) > .5):
        raise ValueError("unseekable receiver window")
    scores = [[None]*len(f["people"]) for f in poses]
    cursor = indices[0]
    crops, keys = [], []
    for i, index in enumerate(indices):
        if index < cursor:
            raise ValueError("unordered pose frames")
        while cursor <= index:
            if not cap.grab():
                raise ValueError("incomplete receiver window")
            cursor += 1
        ok, image = cap.retrieve()
        if not ok:
            raise ValueError("unreadable receiver window")
        for j, person in enumerate(poses[i]["people"]):
            a, b, c, d = person["box"]
            if d-b < 35 or c-a < 10:
                continue
            box = [max(0., a*w/WIDTH), max(0., b*h/HEIGHT), min(w, c*w/WIDTH), min(h, d*h/HEIGHT)]
            crops.append(jersey.patch(image, box))
            keys.append((i, j))
    for (i, j), values in zip(keys, jersey.predict(model, crops), strict=True):
        scores[i][j] = [round(p, 5) for p in values]
    return scores
