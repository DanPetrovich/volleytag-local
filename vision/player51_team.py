"""Optional team checks for a fixed camera looking down the volleyball court."""

import json
import math


def validate_line(line, width, height):
    if (len(line) != 4 or width <= 0 or height <= 0
            or not all(math.isfinite(x) for x in (*line, width, height))):
        raise ValueError("expected two points on the floor under the net")
    x1, y1, x2, y2 = line
    if not (0 <= x1 <= width and 0 <= x2 <= width and 0 <= y1 <= height
            and 0 <= y2 <= height and abs(x2-x1) >= .1*width):
        raise ValueError("net floor points must be in frame and separated horizontally")
    return tuple(line)


def calibration_line(path, width, height):
    """Use only the two centre-line corners, independent of which team starts near."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("kind") != "volleytag.court-calibration" or data.get("schema_version") != 1:
        raise ValueError("expected a VolleyTag court calibration")
    points = dict(zip(data["corner_order"], data["corners"], strict=True))
    if not {"net_left", "net_right"} <= points.keys():
        raise ValueError("missing floor corners under the net")
    w, h = data["image_size"]
    line = validate_line([*points["net_left"], *points["net_right"]], w, h)
    if not math.isclose(width/height, w/h, rel_tol=.01):
        raise ValueError("different camera crop or aspect ratio")
    return validate_line([a*(width/w if i % 2 == 0 else height/h)
                          for i, a in enumerate(line)], width, height)


def other_half(box, side, line):
    """Keep feet within a tenth of a box height on either side of the line."""
    if side not in ("near", "far"):
        raise ValueError("expected near or far")
    x, y, right, bottom = box
    x1, y1, x2, y2 = line
    across = ((x+right)/2 - x1)/(x2-x1)
    floor = y1 + across*(y2-y1)
    if bottom <= y:
        raise ValueError("expected a positive player height")
    offset = (bottom-floor)/(bottom-y)
    return offset < -.10 if side == "near" else offset > .10


def incompatible_shirt(frame, box):
    """Veto strong conflicting colors, not the lack of a visible green stripe."""
    import numpy as np

    x, y, right, bottom = box
    h, w = bottom-y, right-x
    body = frame[max(0, round(y+.19*h)):round(y+.53*h),
                 max(0, round(x+.19*w)):round(right-.19*w)]
    if not body.size:
        return False
    b, g, r = body.astype("int16").transpose(2, 0, 1)
    blue = (b-g > 8) & (b-r > 15)
    light_green = (g-r > 8) & (g-b > 15) & (g > 120)
    red = (r-b > 30) & (r-g > 30) & (r > 110)
    white = np.minimum(np.minimum(b, g), r) > 140
    # A side-on player often has a bright floor reflection on just one side.
    # Keep a box with a substantial dark torso on the other side.
    dark = np.maximum(np.maximum(b, g), r) < 92
    middle = body.shape[1]//2
    bright_kit = (middle > 0 and white.mean() > .36
                  and max(dark[:, :middle].mean(), dark[:, middle:].mean()) < .40)
    return bool(max(blue.mean(), light_green.mean(), red.mean()) > .26 or bright_kit)


def filter_team(frame, rows, side, *, line=None, dark_green_kit=False):
    """Only filter anonymous proposals. The original personal guess remains available."""
    return [c for c in rows
            if (line is None or not other_half(c["box"], side, line))
            and (not dark_green_kit or not incompatible_shirt(frame, c["box"]))]
