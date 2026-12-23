import csv
import json
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate_player51_trajectory as evaluation
import player51_shoes as shoes
import player51_trajectory as motion


def person(x, *, shoe=0., direct=.0, number=0, height=100):
    return dict(box=[x, 0, x+30, height], shoe=shoe, direct_confidence=direct,
                source="direct" if direct else "generic",
                number=[float(i == number) for i in range(4)])


class Motion(unittest.TestCase):
    def test_follow_through_one_bad_detection_with_hidden_shoes(self):
        times = [0., .2, .4, .6, .8]
        target = [person(10+i*20, direct=.9) for i in range(5)]
        false = person(180, direct=.79, number=2)
        direct = [*target[:2], false, *target[3:]]
        groups = [[], [], [person(50)], [], []]
        saved = json.dumps([groups, direct])
        result = motion.stabilize(times, groups, direct, direct)
        self.assertIs(result[2], groups[2][0])
        self.assertEqual([r["box"] for r in result], [r["box"] for r in target])
        self.assertEqual(saved, json.dumps([groups, direct]))

    def test_two_frames_of_wrong_person_and_endpoints(self):
        times = [i*.24 for i in range(6)]
        good = [person(10+5*i, shoe=.91, number=1) for i in range(6)]
        direct = [person(10+5*i, direct=.9) for i in range(6)]
        for indices in [(2, 3), (0,), (5,)]:
            old = list(direct)
            for i in indices:
                old[i] = person(210, direct=.8, number=2)
            result = motion.stabilize(times, [[c] for c in good], old, old)
            self.assertEqual([r["box"] for r in result], [r["box"] for r in good])

    def test_shoes_alone_still_produce_a_motion_path(self):
        groups = [[person(x, shoe=.97)] for x in (10, 15, 20)]
        rows = list(shoes.track_segments([0., .2, .4], groups, [], trajectory=True))
        self.assertEqual([r["trajectory"] for r, _ in rows], [g[0] for g in groups])
        self.assertEqual([r["motion"] for r, _ in rows], ["start", "following", "following"])

    def test_reserve_keeps_only_calibrated_geometry_and_never_votes_for_identity(self):
        primary = person(180, direct=.89)
        next_best = person(30, direct=.31, shoe=1., number=1)
        opponent = person(33, direct=.32, height=40)
        visible = person(350, shoe=1.)
        near_net = person(400)
        candidates = [primary, next_best, opponent, visible, near_net]
        with patch.object(shoes, "observe", return_value=near_net) as observe:
            extra = shoes.motion_reserve(None, candidates, [visible], primary, "near",
                                         (0, 80, 600, 80), False)
        observe.assert_called_once_with(None, near_net, "far")
        self.assertEqual(extra, [{"box": c["box"]} for c in (next_best, near_net)])
        with self.assertRaisesRegex(ValueError, "calibrated"):
            shoes.motion_reserve(None, [], [], None, "near", None, False)
        direct = [person(20, direct=.9), primary, person(40, direct=.9)]
        times = [0., .2, .4]
        options = dict(direct=direct, trajectory=True)
        original = list(shoes.track_segments(times, [[], [], []], [], **options))
        revised = list(shoes.track_segments(times, [[], [], []], [], reserve=[[], extra, []], **options))
        self.assertIs(original[1][0]["trajectory"], primary)
        self.assertIs(revised[1][0]["trajectory"], extra[0])
        for (before, phase), (after, other_phase) in zip(original, revised):
            self.assertEqual(phase, other_phase)
            for key in before.keys() - {"trajectory", "motion"}:
                self.assertEqual(before[key], after[key])

    def test_reacquire_against_a_smooth_high_confidence_wrong_track(self):
        times = [i*.2 for i in range(6)]
        direct = [person(170+i, direct=.95, number=2) for i in range(6)]
        target = [person(10+i, number=1 if i % 2 == 0 else 0,
                         shoe=.65 if i % 2 else 0.) for i in range(6)]
        groups = [[c] for c in target]
        saved = json.dumps([direct, groups])
        first = motion.stabilize(times, groups, direct, direct)
        path = motion.stabilize(times, groups, direct, direct, reacquire=True)
        self.assertEqual(first, direct)
        self.assertEqual(path, target)
        self.assertEqual(json.dumps([direct, groups]), saved)
        self.assertEqual(motion.stabilize(times, groups, direct, direct), first)

    def test_reacquire_does_not_invent_identity_votes_or_repair_across_gaps(self):
        times = [0., .2, .4, .6, .8]
        wrong = person(180, direct=.9, number=2)
        anchor = person(23, number=1, shoe=.96)
        geometry = {"box": [21, 0, 51, 100]}
        self.assertLess(motion.identity_score(wrong, [], wrong, wrong), 0.)
        self.assertEqual(motion.identity_score(geometry, [], wrong, wrong), 0.)
        groups = [[geometry], [anchor], [], [anchor], [geometry]]
        direct = [wrong, anchor, None, anchor, wrong]
        self.assertEqual(motion.stabilize(times, groups, direct, direct, reacquire=True), direct)
        split = list(shoes.track_segments(times[:3], [[], [anchor], []], [.2],
                                          direct=[wrong, anchor, anchor], trajectory=True,
                                          reserve=[[geometry], [], []], reacquire=True))
        self.assertIs(split[0][0]["trajectory"], wrong)
        self.assertEqual(split[1][0]["motion"], "start")

    def test_reacquire_endpoint_needs_an_unambiguous_observation(self):
        times = [0., .2, .4]
        wrong = motion.state(person(220), 0.)
        left, right = [motion.state(person(x), 2.7) for x in (21, 22)]
        alt, rival = [motion.state(person(x), 0.) for x in (20, 45)]
        for options, expected in (([wrong, alt, rival], wrong), ([wrong, alt], alt)):
            self.assertIs(motion.bridge(times, [options, [left], [right]])[0], expected.row)
            self.assertIs(motion.bridge(times, [[right], [left], options])[-1], expected.row)

    def test_reacquire_requires_calibration_and_both_models(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, cv2=Mock()):
            args = (Path("test.mp4"), {}, "far", Path(folder)/"result.csv")
            with self.assertRaisesRegex(ValueError, "shoe-model"):
                shoes.scan(*args, reacquire=True)
            with self.assertRaisesRegex(ValueError, "net line"):
                shoes.scan(*args, reacquire=True, shoe_model="shoe", number_model="jersey")
            self.assertFalse(args[-1].exists())

    def test_isolated_repair_uses_real_detection_and_independent_neighbors(self):
        times = [0., .2, .4]
        a = motion.state(person(10), 2.5)
        b = motion.state(person(12), 2.5)
        wrong = motion.state(person(150), .8)
        candidate = motion.state(person(24), 0.)
        # Isolate the check after the path solver, including the case where
        # the previous correction would be the only evidence for a new one.
        with patch.object(motion, "solve", side_effect=lambda _, sets: [s[0].row for s in sets]):
            middle = motion.bridge(times, [[a], [wrong, candidate], [b]])
            self.assertIs(middle[1], candidate.row)
            weak = motion.state(person(12), .99)
            self.assertIs(motion.bridge(times, [[a], [wrong, candidate], [weak]])[1], wrong.row)
            consecutive = [[a], [wrong, candidate], [wrong, candidate], [b]]
            self.assertEqual(motion.bridge([*times, .6], consecutive),
                             [a.row, wrong.row, wrong.row, b.row])

    def test_velocity_uses_elapsed_time_and_scale(self):
        a, b, c = [motion.state(person(x), 0.) for x in [20, 40, 100]]
        self.assertAlmostEqual(motion.turn(a, b, c, .2, .8), 0.)
        self.assertGreater(motion.turn(a, b, c, .4, .8), 0.)
        self.assertLess(motion.travel(a, c, .7), motion.travel(a, c, .1))
        self.assertEqual(motion.distance(a, c), .8)
        self.assertEqual(motion.distance(motion.state(person(20, height=200), 0.),
                                         motion.state(person(180, height=200), 0.)), .8)

    def test_solver_matches_brute_force_for_uneven_intervals(self):
        ts = [0., .24, .38, .7, .95, 1.2]
        states = [[motion.state(person(x), score) for x, score in group] for group in [
            [(20, 3.)], [(36, 1.9), (130, 3.)], [(42, 2.), (104, 3.)],
            [(80, 2.), (58, 2.)], [(70, 2.), (44, 2.), (170, 2.)], [(86, 2.)]]]

        def total(path):
            reward = sum(c.score for c in path)
            cost = sum(motion.travel(a, b, ts[i+1]-ts[i])
                       for i, (a, b) in enumerate(zip(path, path[1:])))
            bends = sum(motion.turn(a, b, c, ts[i+1]-ts[i], ts[i+2]-ts[i])
                        for i, (a, b, c) in enumerate(zip(path, path[1:], path[2:])))
            return reward-cost-bends

        expected = max(product(*states), key=total)
        self.assertEqual(motion.solve(ts, states), [s.row for s in expected])

    def test_no_interpolation_across_missing_gap_or_side_change(self):
        base = [person(x, direct=.84) for x in [20, 220, 22]]
        groups = [[person(x)] for x in [20, 21, 22]]
        for times in ([0., .1, 1.1], [0., 1., 1.1]):
            self.assertEqual(motion.stabilize(times, groups, base, base), base)
        single = [base[0], None, base[2]]
        times = [0., .1, .2]
        self.assertEqual(motion.stabilize(times, groups, single, single), single)
        self.assertEqual(shoes.motion_state(times, single, 1), "missing")
        self.assertEqual(shoes.motion_state(times, single, 2), "start")
        rows = list(shoes.track_segments(times, groups, [.2], direct=base, trajectory=True))
        self.assertEqual([r["trajectory"] for r, _ in rows], base)
        self.assertEqual([r["motion"] for r, _ in rows], ["start", "jump", "start"])

    def test_real_jump_and_missing_alternative_are_not_hidden(self):
        old = [person(x, direct=.9) for x in [10, 160, 10]]
        for groups in ([[], [], []], [[], [person(10, number=2)], []]):
            self.assertEqual(motion.stabilize([0., .2, .4], groups, old, old), old)
        self.assertEqual(motion.stabilize([0., .2], [[], []], old[:2], old[:2]), old[:2])

    def test_reject_bad_inputs(self):
        for times in ([0., 0.], [0., float("nan")], [.3, .1], [.1]):
            with self.assertRaises(ValueError):
                motion.stabilize(times, [[], []], [None, None], [None, None])
        with self.assertRaises(ValueError):
            motion.state(person(0, height=0), 0.)

    def test_scan_appends_separate_path_and_preserves_every_original_column(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, cv2=Mock()):
            video = Path(folder)/"test.mp4"
            video.touch()
            sys.modules["cv2"].VideoCapture.return_value.read.return_value = (True, object())
            groups = [[person(20, direct=.8)], [person(250, direct=.68), person(30)],
                      [person(40, direct=.8)]]
            cache = dict(schema="volleytag.dense-fused-candidates.v1", video=str(video),
                         times=[0., .2, .4], candidate_sets=groups)
            results = []
            with patch.object(shoes, "observe", side_effect=lambda frame, c, side: c):
                for flag in (False, True):
                    output = Path(folder)/f"{flag}.csv"
                    shoes.scan(video, cache, "far", output, trajectory=flag)
                    with output.open() as handle:
                        results.append(list(csv.DictReader(handle)))
            before, after = results
            self.assertEqual(before, [{k: row[k] for k in before[0]} for row in after])
            self.assertEqual([row["trajectory_changed"] for row in after], ["0", "1", "0"])
            self.assertEqual(after[1]["x1"], "250")
            self.assertEqual(after[1]["trajectory_x1"], "30")
            counts = evaluation.measure(after)
            self.assertEqual(counts["original"], dict(frames=3, positions=3, pairs=2, jumps=2, returns=1))
            self.assertEqual(counts["trajectory"], dict(frames=3, positions=3, pairs=2, jumps=0, returns=0))
            after[2]["trajectory_motion"] = "start"
            self.assertEqual(evaluation.measure(after)["original"]["pairs"], 1)
            self.assertEqual(evaluation.measure(after)["original"]["returns"], 0)
            after[1].update({f"trajectory_{k}": "" for k in ("x1", "y1", "x2", "y2")})
            with self.assertRaisesRegex(ValueError, "coverage"):
                evaluation.measure(after)
