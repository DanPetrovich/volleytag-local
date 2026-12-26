"""Calibrate whole score fields from independent, privately labelled display crops."""

import argparse
import os
from pathlib import Path

from night_tracking import signature
from paired_review import encode, local, read, save_once


def shape(image):
    """Align the bright strokes, keeping aspect ratio and spaces between digits."""
    import cv2
    import numpy as np
    h, w = image.shape
    if not (10 <= h <= 100 and 8 <= w <= 150):
        raise ValueError("use a small single-field crop at the analysis resolution")
    white = np.clip((image.astype(np.float32)-90)/145, 0., 1.)
    count, labels, stats, centers = cv2.connectedComponentsWithStats((white > .45).astype("uint8"))
    keep = [i for i in range(1, count) if stats[i, 3] >= h*.37 and
            abs(centers[i, 1]-h/2) < h*.27 and stats[i, 4] >= .024*h*h]
    if not 1 <= len(keep) <= 2:
        return None
    mask = np.isin(labels, keep)
    y, x = np.where(mask)
    height = y.max()-y.min()+1
    if (not .44*h <= height <= .94*h or not .14 <= (x.max()-x.min()+1)/height <= 1.28
            or x.min() == 0 or y.min() == 0 or x.max() == w-1 or y.max() == h-1):
        return None
    region = cv2.dilate(mask.astype("uint8"), np.ones((3, 3), np.uint8))
    soft = white*region
    if soft.max() < .80:
        return None
    # Subpixel centering limits compression and camera jitter on small numerals.
    def bounds(a):
        s = np.flatnonzero(a > .45)
        if not len(s) or s[0] == 0 or s[-1] == len(a)-1:
            return None
        l, r = s[0], s[-1]
        return (l-(a[l]-.45)/(a[l]-a[l-1]), r+(a[r]-.45)/(a[r]-a[r+1]))
    bx, by = bounds(soft.max(axis=0)), bounds(soft.max(axis=1))
    if not bx or not by:
        return None
    scale = 24/(by[1]-by[0])
    transform = np.float32([[scale, 0, 17.5-sum(bx)*scale/2],
                            [0, scale, 13.5-sum(by)*scale/2]])
    gray = np.clip((image.astype(np.float32)-65)/190, 0., 1.)*region
    return cv2.warpAffine(gray, transform, (36, 28))


def match(image, atlas):
    import numpy as np
    x = shape(image)
    if x is None:
        return None
    loss = {}
    for value, a in atlas:
        error = float(np.mean((x-a)**2))
        loss[value] = min(error, loss.get(value, 1.))
    best, other = sorted(loss, key=loss.get)[:2]
    if loss[best] > .017 or loss[other] < 1.23*loss[best]+.00018:
        return None
    return best


def calibrate(directory, target):
    """Input PNG names start with the whole score followed by a dash and sample ID."""
    import cv2
    local(directory)
    local(target)
    records = []
    for path in sorted(directory.glob("*.png")):
        name, sep, suffix = path.stem.partition("-")
        if path.is_symlink() or not (sep and suffix and name.isdecimal() and 0 <= int(name) < 100):
            raise ValueError("use SCORE-sample.png per cropped field")
        image = cv2.imread(str(path))
        field = shape(image.min(axis=2)) if image is not None else None
        if field is None:
            raise ValueError(f"unreadable calibration crop {path.name}")
        records.append([int(name), (field*255).round().astype("uint8").tobytes().hex()])
    if not set(range(10)).issubset({n for n, _ in records}):
        raise ValueError("provide all single-digit scores")
    save_once(target, encode(dict(samples=records, lock=signature(records))))


def load(path):
    import numpy as np
    local(path)
    data = read(path)
    rows = data["samples"]
    if signature(rows) != data["lock"] or not set(range(10)).issubset({n for n, _ in rows}):
        raise ValueError("changed or incomplete wall calibration")
    atlas = []
    for n, raw in rows:
        if type(n) is not int or not 0 <= n < 100:
            raise ValueError("invalid score")
        atlas.append((n, np.frombuffer(bytes.fromhex(raw), "uint8").reshape(28, 36).astype("float32")/255))
    return atlas, data["lock"]


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    calibrate(args.directory, args.target)
