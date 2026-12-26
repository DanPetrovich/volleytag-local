"""Distinguish a raised moving arm from a rebound near a stationary player."""

from statistics import median

from first_receiver import arm_distance
from receiver_actor import follow
from swing_chain import actor


def raised(poses, point, side, net):
    """Check one track. A player standing in front of a bounce is not enough."""
    other = "near" if side == "far" else "far"
    player = actor(poses, point, side, net)
    if not player or actor(poses, point, other, net):
        return None
    t, x, y = point["time_s"], point["x"], point["y"]
    i, j = next((i, j) for i, frame in enumerate(poses) if frame["t"] == player["time_s"]
                for j, person in enumerate(frame["people"]) if person["box"] == player["box"])
    close, earlier, later = [], [], []
    for k, index in follow(poses, i, j).items():
        dt = poses[k]["t"]-t
        person = poses[k]["people"][index]
        _, top, _, feet = person["box"]
        gap = arm_distance(person, x, y)
        if .15 <= abs(dt) <= .34 and gap < 1:
            (earlier if dt < 0 else later).append(gap)
        if (abs(dt) <= .125 and gap <= .16 and
                feet-y > max(2.4*point["size"], .35*(feet-top))):
            close.append(gap)
    if len(close) < 2 or min(len(earlier), len(later)) < 2:
        return None
    # Reject a hand that only arrives later, e.g. to collect the dead ball.
    # Compare to observed arms on both sides. Missing joints have infinite gap.
    before, after = median(earlier), median(later)
    movement = max(before, after)-min(close)
    if movement < .12 or min(before, after) < min(close)-.05:
        return None
    return dict(player, frames=len(close), movement=round(movement, 3))
