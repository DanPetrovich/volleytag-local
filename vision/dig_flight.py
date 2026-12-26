"""Recover a live-ball turn from measured flight on both sides of a short gap."""

from math import hypot

from swing_frames import HEIGHT, RATE, WIDTH


def leg(samples, index, ball, direction):
    """Fit a short curved path ending at a measured centre, counting each frame once."""
    x, y, _, size = ball
    support = []
    for offset in range(1, 10):
        j = index+direction*offset
        if not 0 <= j < len(samples):
            break
        dt = (samples[j][0]-samples[index][0])*RATE
        for a, b, q, d in samples[j][1]:
            if .4*size <= d <= 2.5*size and hypot(a-x, b-y) < 4.5*size*abs(dt):
                support.append((dt, a-x, b-y, q))
    best = None
    # Short flights have nearly constant projected acceleration. Test a
    # flatter view as well as a broadside view. Allow modest change in depth.
    for curve, perspective in ((.035, 0), (.015, 0), (.035, .03), (.035, -.03)):
        g = size*curve
        offsets = [(dt, dt*(1+perspective*dt), dx, dy-g*dt**2, q)
                   for dt, dx, dy, q in support]
        for dt, scale, dx, dy, _ in offsets:
            if abs(dt) < 1.5:
                continue
            vx, vy = dx/scale, dy/scale
            if direction*vy > -.12*size:
                continue
            matched = {}
            for age, step, u, v, q in offsets:
                error = hypot(vx*step-u, vy*step-v)/size
                if error > .68:
                    continue
                score = (.55+.45*q)*(1-error**2)
                if age not in matched or matched[age][0] < score:
                    matched[age] = score, step, u, v
            if (len(matched) < 3 or min(map(abs, matched)) > 2.1
                    or not any(hypot(u, v+g*age**2) > 1.4*size
                               for age, (_, _, u, v) in matched.items())):
                continue
            weight = sum(z[0] for z in matched.values())
            if best is None or weight > best[0]:
                total = sum(w*s*s for w, s, _, _ in matched.values())
                vx = sum(w*s*u for w, s, u, _ in matched.values())/total
                vy = sum(w*s*v for w, s, _, v in matched.values())/total
                best = (weight, vx, vy, vx*perspective, g+vy*perspective, len(matched))
    return best


def segments(samples, stamp, direction):
    for i, (t, balls) in enumerate(samples):
        if not -.23 <= (t-stamp)*direction <= .39:
            continue
        for x, y, q, diameter in balls:
            d = min(32., max(10., diameter))
            model = leg(samples, i, (x, y, q, d), direction)
            if model:
                yield t, x, y, d, model


def project(segment, t):
    anchor, x, y, d, (_, vx, vy, ax, ay, _) = segment
    dt = (t-anchor)*RATE
    return x+dt*(vx+dt*ax), y+dt*(vy+dt*ay), vx+2*ax*dt, vy+2*ay*dt


def intersections(samples, stamp, original):
    """Meet in time as well as space. Never add imputed frames to the observations."""
    left = list(segments(samples, stamp, -1))
    right = list(segments(samples, stamp, 1))
    support = {}
    for side, segments_on_side in ((-1, left), (1, right)):
        for segment in segments_on_side:
            seen = set()
            for t, balls in original:
                if not 0 <= (t-segment[0])*RATE*side <= 9.1:
                    continue
                u, v, _, _ = project(segment, t)
                if any(hypot(a-u, b-v) < .75*segment[3] for a, b, _, _ in balls):
                    seen.add(t)
            support[side, segment] = seen
    for a in left:
        for b in right:
            gap = (b[0]-a[0])*RATE
            if not 0 <= gap <= 9.1 or max(a[3], b[3]) > 2.4*min(a[3], b[3]):
                continue
            # One detection cannot support both flights at a shared anchor.
            before, after = support[-1, a], support[1, b]
            seen = [len(before-after), len(after-before)]
            if min(seen) < 1 or sum(seen) < 4:
                continue
            size = (a[3]+b[3])*.5
            if hypot(b[1]-a[1], b[2]-a[2]) > size*(1+4*gap):
                continue
            steps = max(1, round(5*gap))
            for i in range(steps+1 if gap else 1):
                t = a[0]+(b[0]-a[0])*i/steps
                if abs(t-stamp) > .23 or max(b[0]-t, t-a[0]) > .205:
                    continue
                x, y, vx, vy = project(a, t)
                u, v, wx, wy = project(b, t)
                error = hypot(x-u, y-v)/size
                if (error > .85 or not 0 < (x+u)/2 < WIDTH or not 0 < (y+v)/2 < HEIGHT
                        or vy < .2*size or wy > -.15*size or vy-wy < .8*size):
                    continue
                quality = (a[4][0]+b[4][0]+.25*sum(seen) - 2*error - .24*gap - 3*abs(t-stamp))
                yield dict(time_s=round(t, 6), x=round((x+u)/2, 2), y=round((y+v)/2, 2),
                           size=round(size, 2), gap=round(gap), score=round(quality, 3),
                           support=[a[4][-1], b[4][-1]], detector=seen,
                           motion=[round(r/size, 3) for r in (vx, vy, wx, wy)])


def locate(samples, motion, stamp):
    """Report a turn separately from a possible impact on the court."""
    combined = [(t, balls+extra) for (t, balls), extra in zip(samples, motion, strict=True)]
    candidates = sorted(intersections(combined, stamp, samples), key=lambda p: -p["score"])
    if not candidates or candidates[0]["score"] < 8:
        return None, "insufficient"
    point = candidates[0]
    for other in candidates[1:]:
        if other["score"] < point["score"]-1.5:
            break
        if (abs(other["time_s"]-point["time_s"]) > .12 or
                hypot(other["x"]-point["x"], other["y"]-point["y"]) > 2.5*point["size"]):
            return None, "competing"
    # Changes of vertical velocity alone also occur at a floor bounce.
    # Retain this evidence but do not use it to start an additional sequence.
    vx, vy, wx, wy = point["motion"]
    if abs(vx-wx) < .55+.20*abs(vx) and -wy <= 1.35*vy:
        return point, "possible_floor"
    return point, "flight"
