"""Optional local search for missed receptions. Never modify a forecast or journal."""

import argparse
import os
from pathlib import Path
from urllib.parse import quote

import floor_bounce
import floor_video
import receiver_actor
import receiver_gap
import receiver_identity
import receiver_overhead
import receiver_pose
import sequence_video
import team_sequence
from contact_evidence import atomic_json
from first_receiver import attribute
from night_contact import save_report, source_data, tracker_cache
from night_sweep import Source
from night_tracker import profile_geometry
from night_tracking import load_track, signature
from paired_review import digest, encode, number, read
from personal_rallies import local
from point_review import build_queue
from serve_reception import load_ball_model, observe, propose, serving_team

WEIGHTS = Path("vision/models/ball-detector-v1-best.pt")


def schedule(rows):
    """Keep unknown servers eligible, including opening rallies and score gaps."""
    seen, previous = set(), None
    for r in rows:
        key = r["id"]
        if (key in seen or not number(r["start"]) or not number(r["end"])
                or not 0 <= r["start"] < r["end"]
                or previous and (r["set"] < previous["set"] or r["start"] <= previous["start"])):
            raise ValueError("invalid rally sequence")
        seen.add(key)
        row = {k: r.get(k) for k in ("id", "set", "start", "end", "before", "after")}
        for side in ("before", "after"):
            score = row[side]
            if not (isinstance(score, list) and len(score) == 2 and
                    all(type(x) is int and x >= 0 for x in score)):
                row[side] = None
        server = None
        if previous and previous["before"] and previous["after"]:
            server = serving_team(previous, row)
        yield row, server
        previous = row


class ArmCache:
    """Load pose weights only on a cache miss, independently of the ball observations."""

    def __init__(self, reader, cache, cached_only):
        self.reader, self.cache, self.cached_only = reader, cache, cached_only
        self.model = None
        self.version = signature([digest(Path(receiver_pose.__file__)), digest(receiver_pose.WEIGHTS)])
        self.rules = signature([self.version, digest(Path(__file__).with_name("first_receiver.py"))])

    def window(self, key, hit, track):
        token = signature([key, self.version, hit])
        path = self.cache/("arms-"+token+".json")
        if not path.exists():
            if self.cached_only:
                raise ValueError("missing receiver poses")
            if self.model is None:
                self.model = receiver_pose.load_pose()
            reader = self.reader
            poses = receiver_pose.observe_arms(reader.capture, reader.fps, reader.offset, hit, track, self.model)
            atomic_json(path, dict(poses=poses, lock=signature([token, poses])))
        packet = read(path)
        poses = packet["poses"]
        if packet["lock"] != signature([token, poses]):
            raise ValueError("invalid receiver poses")
        return poses


class IdentityCache:
    """Keep number readings separate so gap checks never invalidate existing arm or ball data."""

    def __init__(self, reader, cache, cached_only):
        self.reader, self.cache, self.cached_only = reader, cache, cached_only
        self.model = None
        self.version = signature([digest(Path(m.__file__)) for m in (receiver_identity, receiver_identity.jersey)]
                                 + [digest(receiver_identity.WEIGHTS)])
        self.rules = signature([self.version] + [digest(Path(m.__file__)) for m in
                                                (receiver_gap, receiver_actor, receiver_overhead)])

    def window(self, key, poses):
        token = signature([self.version, key, poses])
        path = self.cache/("numbers-"+token+".json")
        if not path.exists():
            if self.cached_only:
                raise ValueError("missing receiver numbers")
            if self.model is None:
                self.model = receiver_identity.load()
            scores = receiver_identity.numbers(self.reader, poses, self.model)
            atomic_json(path, dict(scores=scores, lock=signature([token, scores])))
        packet = read(path)
        scores = packet["scores"]
        if (packet["lock"] != signature([token, scores]) or len(scores) != len(poses)
                or any(len(row) != len(frame["people"]) for row, frame in zip(scores, poses))):
            raise ValueError("invalid receiver numbers")
        return scores


class SequenceCache:
    """Keep full-width observations independent of court calibration and receiver rules."""

    def __init__(self, reader, cache, cached_only, profile, rows):
        self.reader, self.cache, self.cached_only = reader, cache, cached_only
        self.courts = {s: profile_geometry(profile, sequence_video.WIDTH, sequence_video.HEIGHT, s)[:2]
                       for s in {r["set"] for r in rows}}
        self.version = signature([digest(Path(sequence_video.__file__)), digest(WEIGHTS)])
        self.rules = signature([self.version, profile] + [digest(Path(m.__file__)) for m in
                                                        (team_sequence, receiver_gap)])

    def window(self, key, row, model):
        start, end = max(0., row["start"]-.14), min(row["start"]+2.7, row["end"]+.32)
        token = signature([self.version, key, start, end])
        path = self.cache/("court-ball-"+token+".json")
        if not path.exists():
            if self.cached_only:
                raise ValueError("missing team sequence")
            if model is None:
                model = load_ball_model(WEIGHTS)
            samples = sequence_video.observe(self.reader, start, end, model)
            atomic_json(path, dict(samples=samples, lock=signature([token, samples])))
        packet = read(path)
        samples = packet["samples"]
        if not samples or packet["lock"] != signature([token, samples]):
            raise ValueError("invalid team sequence")
        return samples, model


class FloorCache:
    """Keep local motion observations independent of queue and contact decisions."""

    def __init__(self, reader, cache, cached_only, order):
        self.reader, self.cache, self.cached_only = reader, cache, cached_only
        self.version = signature([digest(Path(m.__file__)) for m in (floor_video, team_sequence)])
        self.rules = signature([self.version, order.rules, digest(Path(floor_bounce.__file__))])

    def window(self, key, hit, wide, track):
        token = signature([self.version, key, hit, wide])
        path = self.cache/("floor-"+token+".json")
        if not path.exists():
            if self.cached_only:
                raise ValueError("missing floor observation")
            observation = floor_video.observe(self.reader, hit, wide, track)
            atomic_json(path, dict(observation=observation, lock=signature([token, observation])))
        packet = read(path)
        observation = packet["observation"]
        if packet["lock"] != signature([token, observation]):
            raise ValueError("invalid floor observation")
        return observation


def scan(reader, rows, tracks, cache, video_hash, *, cached_only=False, first_receiver=False,
         recover_gaps=False, team_profile=None, check_floor=False):
    """The detector sees only video, tracks, rally boundaries and score changes."""
    if not rows or set(tracks) != {r["id"] for r in rows}:
        raise ValueError("incomplete tracks")
    if check_floor and team_profile is None:
        raise ValueError("floor check requires team profile")
    code = signature([digest(Path(__file__).with_name(name)) for name in
                      ("serve_reception.py", "block_sweep.py")] + [digest(WEIGHTS)])
    if not cached_only:
        cache.mkdir(parents=True, exist_ok=True)
    model, results = None, []
    order = SequenceCache(reader, cache, cached_only, team_profile, rows) if team_profile is not None else None
    floor = FloorCache(reader, cache, cached_only, order) if check_floor else None
    arms = ArmCache(reader, cache, cached_only) if first_receiver or recover_gaps or order else None
    identities = IdentityCache(reader, cache, cached_only) if recover_gaps else None
    fps, offset = reader.fps, reader.offset
    for row, server in schedule(rows):
        track = tracks[row["id"]]
        hit = None
        if server != "own":
            key = signature([code, video_hash, fps, offset, row, track])
            path = cache/(key+".json")
            if not path.exists():
                if cached_only:
                    raise ValueError("missing reception cache")
                if model is None:
                    model = load_ball_model(WEIGHTS)
                samples = observe(reader.capture, fps, offset, row, track, model)
                atomic_json(path, dict(samples=samples, lock=signature([key, samples])))
            packet = read(path)
            samples = packet["samples"]
            if not samples or packet["lock"] != signature([key, samples]):
                raise ValueError("invalid reception cache")
            hit = propose(samples, track, offset, row, server)
            if arms and hit:
                poses = arms.window(key, hit, track)
                decision = attribute(samples, poses, track, offset, hit)
                if identities and decision["receiver"] == "unknown" and poses:
                    scores = identities.window(key, poses)
                    decision = receiver_gap.recover(samples, poses, scores, track, offset, hit, decision)
                    decision = receiver_actor.resolve(samples, poses, scores, track, offset, hit, decision)
                    decision = receiver_overhead.resolve(samples, poses, scores, track, offset, hit, decision)
                if order:
                    wide, model = order.window(key, row, model)
                    side, net = order.courts[row["set"]]
                    sequence = team_sequence.analyze(wide, row, hit, poses, track, offset, side, net,
                                                     lambda point: arms.window(key, point, track))
                    decision = team_sequence.route(decision, sequence)
                    if floor:
                        observation = floor.window(key, hit, wide, track)
                        impact = floor_bounce.analyze(observation, poses, wide, samples, row, hit, side, net,
                                                      server=server)
                        decision = floor_bounce.route(decision, sequence, impact)
                        hit["floor"] = impact
                    hit["sequence"] = sequence
                hit["attribution"] = decision
        results.append(dict(row, server=server, proposal=hit))
    metadata = dict(receiver_rules=arms.rules) if arms else {}
    if identities:
        metadata["gap_rules"] = identities.rules
    if order:
        metadata["sequence_rules"] = order.rules
    if floor:
        metadata["floor_rules"] = floor.rules
    return dict(code=code, rows=results, fps=fps, offset=offset, **metadata)


def additions(rows, views):
    """At most one reception per rally, even if another action occurs there."""
    if len(views) != len(rows) or set(views) != {r["id"] for r in rows}:
        raise ValueError("mismatched reception timeline")
    return [r["proposal"] for r in rows if r["proposal"] and
            not any(e["action"] == "reception" for view in views[r["id"]] for e in view)]


def queues(result, views):
    """Partition only newly suggested replays. Preserve every marker and all original actions."""
    items = additions(result["rows"], views)
    if "receiver_rules" not in result:
        return dict(items=items)
    return dict(items=[x for x in items if not x["attribution"]["reserve"]],
                reserve=[x for x in items if x["attribution"]["reserve"]])


def cards(report, title, prefix="", *, queue="items"):
    by_id = {r["id"]: r for r in report["rows"]}
    items = []
    for item in report[queue]:
        key = item["rally"]
        row = by_id[key]
        items.append(dict(key=prefix+key, rally=key, set=row["set"], game=title, action="reception",
                          video=report["video"], start=row["start"], focus=item["time_s"],
                          end=min(row["end"], item["time_s"]+.65)))
    return items


def run(folder, *, tracker=None, cached_only=False, first_receiver=False, recover_gaps=False,
        team_profile=None, check_floor=False):
    src, video, video_hash, views = source_data(folder, False)
    cache = tracker_cache(folder, tracker)
    tracks = {r["id"]: load_track(cache, r) for r in src["rows"]}
    reader = Source(video)
    try:
        result = scan(reader, src["rows"], tracks, folder/"serve-cache", video_hash,
                      cached_only=cached_only, first_receiver=first_receiver, recover_gaps=recover_gaps,
                      team_profile=team_profile, check_floor=check_floor)
    finally:
        reader.capture.release()
    if (src, video, video_hash, views) != source_data(folder, False):
        raise ValueError("inputs changed during scan")
    report = dict(result, schema=1, video="/"+quote(video.as_posix()), video_sha256=video_hash,
                  selection=src["lock"], tracker=cache.name, **queues(result, views))
    path = folder/("receptions-"+signature(report)+".json")
    save_report(path, encode(report)+"\n")
    return path, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tracker")
    parser.add_argument("--cached-only", action="store_true")
    parser.add_argument("--first-receiver", action="store_true",
                        help="compare forearms and keep unlikely personal receptions in a separate reserve")
    parser.add_argument("--recover-gaps", action="store_true",
                        help="include --first-receiver and check player identity across short occlusions")
    parser.add_argument("--team-sequence", type=Path, metavar="PROFILE",
                        help="include --first-receiver and check the order of touches using a tracking profile")
    parser.add_argument("--check-floor", action="store_true",
                        help="reserve likely floor rebounds with --team-sequence")
    parser.add_argument("--review", type=Path, help="new directory for optional replays")
    args = parser.parse_args()
    if args.check_floor and not args.team_sequence:
        parser.error("--check-floor requires --team-sequence PROFILE")
    os.umask(0o077)
    path, report = run(args.folder, tracker=args.tracker, cached_only=args.cached_only,
                       first_receiver=args.first_receiver, recover_gaps=args.recover_gaps,
                       team_profile=read(args.team_sequence) if args.team_sequence else None,
                       check_floor=args.check_floor)
    print(path)
    print(len(report["rows"]), "rallies,", len(report["items"]), "additional replays")
    if "reserve" in report:
        print(len(report["reserve"]), "additional replays in reserve")
    if args.review and (report["items"] or report.get("reserve")):
        local(args.review)
        args.review.mkdir(parents=True, exist_ok=False)
        if report["items"]:
            print(build_queue(cards(report, "Приём подачи"), args.review, reception=True))
        if report.get("reserve"):
            reserve = args.review/"reserve"
            reserve.mkdir()
            print(build_queue(cards(report, "Приём подачи", queue="reserve"), reserve, reception=True))


if __name__ == "__main__":
    main()
