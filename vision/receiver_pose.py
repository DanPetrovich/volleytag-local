"""Local multi-player pose evidence for first-pass review, on the ball detector's clock."""

from pathlib import Path

from serve_reception import HEIGHT, WIDTH, load_ball_model


WEIGHTS = Path("yolo11n-pose.pt")


def load_pose():
    return load_ball_model(WEIGHTS)


def observe_arms(capture, fps, offset, hit, track, model):
    """Keep neighbouring players in view. Return shoulders, elbows and wrists in ball coordinates."""
    import cv2
    w, h = track["width"], track["height"]
    if (capture.get(3), capture.get(4)) != (w, h):
        raise ValueError("unexpected pose frame dimensions")
    t = hit["time_s"]
    nearest = min((s for s in track["samples"] if s["box"]),
                  key=lambda s: abs(s["t"]+offset-t), default=None)
    if not nearest or abs(nearest["t"]+offset-t) > .40:
        return []
    x1, y1, x2, y2 = nearest["box"]
    side = min(w, h, max(round(w*.26), round((y2-y1)*4.3)))
    left = max(0, min(w-side, round(hit["x"]*w/WIDTH - side/2)))
    top = max(0, min(h-side, round(hit["y"]*h/HEIGHT - side*.42)))
    step = max(1, round(fps/25))
    center = round((t-offset)*fps)
    radius = round(.44*fps/step)
    first, last = max(0, center-radius*step), min(int(capture.get(7))-1, center+radius*step)
    if first >= last or not capture.set(1, first) or abs(capture.get(1)-first) > .5:
        raise ValueError("cannot seek to reception")
    times, crops, poses = [], [], []
    for i in range(first, last+1):
        if not capture.grab():
            raise ValueError("incomplete reception")
        if (i-center) % step:
            continue
        ok, image = capture.retrieve()
        if not ok:
            raise ValueError("cannot decode reception")
        times.append(round(i/fps+offset, 6))
        crops.append(image[top:top+side, left:left+side].copy())

    def point(x, y):
        return [round((x+left)*WIDTH/w, 2), round((y+top)*HEIGHT/h, 2)]

    for j in range(0, len(crops), 8):
        batch = crops[j:j+8]
        preds = model.predict(batch, device="cpu", imgsz=640, batch=len(batch),
                              conf=.16, verbose=False, classes=[0])
        for stamp, pred in zip(times[j:j+8], preds, strict=True):
            people = []
            for box, joints in zip(pred.boxes.xyxy.tolist(), pred.keypoints.data.tolist(), strict=True):
                rect = point(*box[:2])+point(*box[2:])
                arms = [point(x, y)+[round(q, 4)] for x, y, q in joints[5:11]]
                people.append(dict(box=rect, joints=arms))
            poses.append(dict(t=stamp, people=people))
    return poses
