"""Additional moving colour candidates on the detector's frame clock."""

from pathlib import Path
import subprocess

import floor_video
from night_tracking import signature
from paired_review import digest, encode, read, save_once
from swing_frames import RATE, interval


def decode(video, start, end):
    import numpy as np
    # floor_video.motion maps a 960x540 image back to the 1280x720 court.
    command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-ss", str(start),
               "-t", str(end-start), "-i", str(video), "-an", "-filter_threads", "1",
               "-vf", f"fps={RATE},scale=960:540", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    previous = None
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        while chunk := process.stdout.read(960*540*3):
            frame = np.frombuffer(chunk, np.uint8).reshape((540, 960, 3))
            yield floor_video.motion(frame, previous) if previous is not None else []
            previous = frame
        if process.wait():
            raise ValueError("cannot decode motion interval")


def scan(detector, video, lock, item, frames):
    if not frames:
        return []
    start, end = interval(item)
    token = signature([digest(Path(__file__)), digest(Path(floor_video.__file__)),
                       lock, start, end, RATE])
    path = detector.folder/(token+".json")
    if path.is_symlink():
        raise ValueError("unexpected link")
    if not path.exists():
        if detector.cached_only:
            raise ValueError("missing colour observations")
        motion = list(decode(video, start, end))
        if len(motion) != len(frames):
            raise ValueError("motion and detector frame counts differ")
        save_once(path, encode(dict(motion=motion, lock=signature([token, motion]))))
    packet = read(path)
    if packet["lock"] != signature([token, packet["motion"]]):
        raise ValueError("changed colour observations")
    if len(packet["motion"]) != len(frames) or any(
            abs(frame["t"]-start-(j+.5)/RATE) > .00001 for j, frame in enumerate(frames)):
        raise ValueError("motion and detector clocks differ")
    return packet["motion"]
