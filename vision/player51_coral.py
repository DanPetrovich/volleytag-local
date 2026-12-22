"""Optional single-frame cue for #51 in a dark jersey and coral shoes."""

import argparse
import csv
import json
from pathlib import Path

from route_player51_temporal import iou


def fraction(frame, box, side):
    """Fraction of bright, redder-than-the-floor pixels in the shoe region."""
    import numpy as np

    height, width = frame.shape[:2]
    x, y, right, bottom = box
    h, w = bottom-y, right-x
    if (bottom <= height*.27 or h <= height*.09 or w <= 0
            or not .1*width < (x+right)/2 < .91*width
            or (side == "far" and bottom >= height*.61)
            or (side == "near" and bottom <= height*.44)):
        return 0.
    shirt = frame[max(0, round(y+.23*h)):round(y+.55*h),
                  max(0, round(x+.2*w)):round(right-.2*w)]
    if not shirt.size or np.mean(np.max(shirt, axis=2) < 100) <= .22:
        return 0.
    shoes = frame[max(0, round(bottom-.15*h)):round(bottom+.035*h),
                  max(0, round(x-.04*h)):round(right+.04*h)]
    if not shoes.size:
        return 0.
    b, g, r = shoes.astype("float32").transpose(2, 0, 1)
    return float(np.mean((r > 185) & (r-g > 25) & (r-b > 15) & (r-g > .5*(g-b))))


def contrast_score(frame, box, side):
    """Require orange pixels to stand out against patches either side of the feet."""
    import numpy as np

    absolute = fraction(frame, box, side)
    if not absolute:
        return 0.
    x, y, right, bottom = box
    h = bottom-y
    height, width = frame.shape[:2]
    top = max(0, round(bottom-.14*h))
    end = min(height, round(bottom+.045*h))
    left = max(0, round(x-.04*h))
    stop = min(width, round(right+.04*h))
    pad = round(.25*h)
    feet = frame[top:end, left:stop]
    surround = np.concatenate((frame[top:end, max(0, left-pad):left],
                               frame[top:end, stop:stop+pad]), axis=1)
    if not feet.size or not surround.size:
        return 0.

    def redness(image):
        b, g, r = image.astype("float32").transpose(2, 0, 1)
        return r-g-.65*np.maximum(g-b, 0)

    b, g, r = feet.astype("float32").transpose(2, 0, 1)
    contrast = redness(feet) - np.median(redness(surround))
    local = float(np.mean((contrast > 10) & (r > 160) & (r-g > 22) & (r-b > 10)))
    return (absolute*local)**.5 if local >= .03 else 0.


def choose(frame, candidates, side, *, local_contrast=False):
    """Keep the original proposal separately. Absence of color is never a veto."""
    if side not in ("near", "far"):
        raise ValueError("specify the side occupied by player 51")
    direct = [c for c in candidates if c["direct_confidence"] >= .05]
    base = max(direct, key=lambda c: c["direct_confidence"], default=None)
    people = [c for c in candidates if c["source"] in ("generic", "both")]
    score, minimum, margin = ((contrast_score, .05, 1.1) if local_contrast
                              else (fraction, .035, 2.))
    ranked = sorted(((score(frame, c["box"], side), c) for c in people),
                    key=lambda pair: pair[0], reverse=True)
    if (not ranked or ranked[0][0] <= minimum
            or (len(ranked) > 1 and ranked[0][0] <= margin*ranked[1][0])):
        return base, None
    cue = ranked[0][1]
    if base and (base["direct_confidence"] >= .40 or iou(base["box"], cue["box"]) >= .3):
        return base, cue
    return cue, cue


def compare(video, cache, side, output, *, local_contrast=False):
    import cv2

    if cache["schema"] != "volleytag.dense-fused-candidates.v1":
        raise ValueError("expected dense player cache")
    if not video.is_file() or video.resolve() != Path(cache["video"]).resolve():
        raise ValueError("expected the original local video")
    if output.exists():
        raise FileExistsError(output)
    cap = cv2.VideoCapture(str(video))
    rows = []
    try:
        for t, candidates in zip(cache["times"], cache["candidate_sets"], strict=True):
            if not cap.set(cv2.CAP_PROP_POS_MSEC, t*1000):
                raise ValueError(f"could not seek to {t}")
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"could not decode frame at {t}")
            best, cue = choose(frame, candidates, side, local_contrast=local_contrast)
            if best:
                primary = max(candidates, key=lambda c: c["direct_confidence"])
                source = ("coral" if best is cue and
                          (best is not primary or best["direct_confidence"] < .05) else "direct")
                rows.append([t, "visible", source, *best["box"]])
            else:
                rows.append([t, "missing", "", "", "", "", ""])
    finally:
        cap.release()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "state", "source", "x1", "y1", "x2", "y2"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--side", required=True, choices=["near", "far"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-contrast", action="store_true",
                        help="Also compare shoe color with the surrounding floor")
    args = parser.parse_args()
    compare(args.video, json.loads(args.cache.read_text(encoding="utf-8")), args.side, args.output,
            local_contrast=args.local_contrast)
