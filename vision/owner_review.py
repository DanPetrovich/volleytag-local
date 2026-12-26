"""Additional evidence for first contacts. No access to grades or journal entries."""

from math import hypot

from contact_owner import resolve
from contact_pose import LimbCache
from contact_zoom import ZoomCache
from dig_elevation import raised
from dig_flight import locate
from team_sequence import bends


def displaced(samples, motion, stamp, close, side, net):
    """Look farther only after a miss. Do not mix two different contacts."""
    choices = [p for p in bends(samples, stamp-1.0) if abs(p["time_s"]-stamp) <= .55]
    if not choices:
        # A long enough interruption can hide the bend itself. Inspect both
        # flanks symmetrically and abstain if they point to different contacts.
        turns = []
        for offset in (-.39, .39):
            point, status = locate(samples, motion, stamp+offset)
            if status == "competing":
                return None
            if point and .23 < abs(point["time_s"]-stamp) <= .55:
                turns.append((point, status))
        if len(turns) == 1 and turns[0][1] == "flight":
            return turns[0][0]
        return None
    if len(choices) != 1 or abs(choices[0]["time_s"]-stamp) <= .23:
        return None
    point = choices[0]
    turn, status = locate(samples, motion, point["time_s"])
    if (turn is None or abs(turn["time_s"]-point["time_s"]) > .12 or
            hypot(turn["x"]-point["x"], turn["y"]-point["y"]) > 2*point["size"]):
        return None
    if status != "flight" and not (status == "possible_floor" and raised(close(turn), turn, side, net)):
        return None
    return point


def unknown(reason):
    return dict(player="unknown", part=None, reason=reason, point=None)


class OwnerReview:
    def __init__(self, detector, offset_search=False):
        self.limbs = LimbCache(detector)
        self.zoom = ZoomCache(self.limbs)
        self.offset_search = offset_search

    def inspect(self, video, lock, item, point, side, net, orange, close):
        wide = self.limbs.scan(video, lock, item, point)

        def zoom():
            return self.zoom.scan(video, lock, item, point, close(point), wide)

        return resolve(wide, point, side, net, orange, zoom)

    def review(self, video, lock, item, profile, side, net, frames, motion, first, recovery, close):
        point = first
        shifted = False
        if not point:
            status = recovery["status"]
            if status in ("flight", "elevated"):
                point = recovery["point"]
            elif status == "insufficient" and self.offset_search:
                samples = [(f["t"], f["balls"]) for f in frames]
                point = displaced(samples, motion, item["time_s"], close, side, net)
                shifted = True
            if not point:
                return unknown(status)
        result = self.inspect(video, lock, item, point, side, net, profile["orange"], close)
        if shifted and (result["player"] != "51" or
                        result["reason"] != "linked" and result["votes"]["detector"] < 2):
            return unknown("unconfirmed_offset")
        return dict(result, point=point, shifted=shifted)
