"""Wide court ball observations for the serve and the receiving team's first pass."""

import math

from serve_reception import HEIGHT, WIDTH


def observe(reader, start, end, model):
    """Retain the full width so that the initial passer can be outside the player's crop."""
    import cv2

    cap, fps, offset = reader.capture, reader.fps, reader.offset
    step = max(1, round(fps/25))
    first = max(0, math.floor((start-offset)*fps))
    last = min(int(cap.get(7))-1, math.ceil((end-offset)*fps))
    if first >= last or not cap.set(1, first) or abs(cap.get(1)-first) > .5:
        raise ValueError("unseekable sequence")
    rows, batch = [], []
    for i in range(first, last+1):
        if not cap.grab():
            raise ValueError("incomplete sequence")
        if (i-first) % step:
            continue
        ok, image = cap.retrieve()
        if not ok:
            raise ValueError("undecodable sequence")
        batch.append(cv2.resize(image, (WIDTH, HEIGHT)))
        rows.append([round(i/fps+offset, 6), []])
        if len(batch) == 8 or i+step > last:
            preds = model.predict(batch, device="cpu", imgsz=960, batch=len(batch),
                                  conf=.035, classes=[0], verbose=False, rect=True)
            for (_, balls), pred in zip(rows[-len(batch):], preds, strict=True):
                for (x, y, w, h), q in zip(pred.boxes.xywh.tolist(), pred.boxes.conf.tolist(), strict=True):
                    balls.append([round(x, 2), round(y, 2), round(q, 4), round(max(w, h), 2)])
            batch.clear()
    return rows
