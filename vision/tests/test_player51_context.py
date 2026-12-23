import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import player51_context as ctx


def person(x, y=100, *, number=51, shoe=0., deep=False, ball=False, direct=.1):
    return dict(box=[x, y, x+40, y+100], shoe=shoe,
                number=[float(number == n) for n in (None, 51, 57, 42)],
                direct_confidence=direct, deep=deep, ball=ball)


def evaluate(trace, groups=None, **options):
    times = [i*.2 for i in range(len(trace))]
    return ctx.classify(times, groups or [[c] if c else [] for c in trace], trace,
                        options.pop("cuts", []), (640, 360), **options)


class PlayerContext(unittest.TestCase):
    def test_end_line_perspective_and_side(self):
        line = [20, 150, 520, 250]
        self.assertTrue(ctx.behind(person(30), line, "near"))
        self.assertFalse(ctx.behind(person(30), line, "far"))
        self.assertTrue(ctx.behind(person(440), line, "far"))
        self.assertFalse(ctx.behind(person(440), None, "far"))
        self.assertFalse(ctx.behind(person(580), line, "near"))

    def test_service_is_separate_from_occlusion(self):
        server = person(150, deep=True, ball=True)
        other = person(160, 150, number=57)
        trace = [server, server, other, server, server]
        result = evaluate(trace, [[server, other]]*5)
        self.assertEqual(result[2], dict(person=server, phase="serve_setup",
                                         visibility="occluded", reason="serve_recovery"))
        self.assertIs(trace[2], other)

    def test_requires_ball_identity_and_persistence(self):
        server = person(100, deep=True, ball=True)
        plain = dict(server, ball=False)
        unknown = person(100, deep=True, ball=True, number=None, direct=.92)
        for trace in ([plain]*6, [dict(server, deep=False)]*5, [server, server],
                      [plain, server, plain], [unknown, server, unknown, unknown]):
            self.assertTrue(all(c["phase"] == "unknown" for c in evaluate(trace)))
        target = person(400, shoe=.99)
        result = evaluate([server]*6, [[server, target]]*6)
        self.assertTrue(all(c["phase"] == "unknown" for c in result))

    def test_occluder_can_play_on_the_other_side(self):
        a, b = person(100), person(106)
        blocker = person(120, 139, number=42)
        people = [[a], [blocker], [b]]
        res = evaluate([a, None, b], people=people)
        self.assertEqual(res[1]["visibility"], "occluded")
        self.assertIsNone(res[1]["person"])
        self.assertEqual(res[1]["reason"], "review")
        self.assertEqual(evaluate([a, None, b])[1]["visibility"], "unknown")

    def test_recover_only_observed_candidates(self):
        a, b = person(240), person(255)
        alternative = person(250, shoe=.92)
        rival = person(70, number=57)
        trace = [a, rival, b]
        groups = [[a], [rival, alternative], [b]]
        self.assertIs(evaluate(trace, groups)[1]["person"], alternative)
        self.assertIs(evaluate(trace, groups, cuts=[2])[1]["person"], rival)
        self.assertIs(ctx.classify([0., .2, 1.], groups, trace, [], (640, 360))[1]["person"], rival)
        server = person(250, deep=True, ball=True, number=None, direct=.95)
        self.assertIs(evaluate(trace, [[a], [rival, server], [b]])[1]["person"], rival)

    def test_exit_then_reentry_and_no_jump_to_a_decoy(self):
        leaving = [person(x) for x in (80, 60, 35, 10, 0)]
        decoy = person(400, number=None, direct=.94)
        entering = [person(0, number=None), person(20), person(50)]
        res = evaluate(leaving+[decoy]*6+entering)
        self.assertEqual([r["reason"] for r in res[5:11]], ["review_exit"]*2+["exit"]*4)
        self.assertTrue(all(r["person"] is None for r in res[5:11]))
        self.assertIs(res[11]["person"], entering[0])
        self.assertEqual(evaluate(leaving+[decoy], cuts=[5])[-1]["reason"], "keep")
        self.assertEqual(evaluate([person(0)]*5+[decoy])[-1]["reason"], "keep")

    def test_early_switch_before_exit(self):
        real = [person(x) for x in (110, 90, 70, 50, 30, 10, 0)]
        decoy = person(360, number=57)
        trace = real[:4]+[decoy]*7
        res = evaluate(trace, [[c, decoy] for c in real]+[[decoy]]*4)
        self.assertEqual([r["person"] for r in res[:7]], real)
        self.assertEqual(res[4]["reason"], "edge_recovery")
        self.assertEqual(res[-1]["visibility"], "outside")

    def test_bottom_clipping_while_waiting_does_not_imply_exit(self):
        trace = [person(100+i*10, 260) for i in range(7)]+[None]*4
        self.assertFalse(any(c["visibility"] == "outside" for c in evaluate(trace)))

    def test_isolated_shoe_sighting_does_not_end_absence(self):
        leaving = [person(x) for x in (560, 580, 595, 600)]
        decoy = person(180, number=None, direct=.9)
        sighting = person(180, number=None, shoe=.98)
        result = evaluate(leaving+[decoy]*4+[sighting]+[decoy]*26)
        self.assertEqual(result[8]["reason"], "review")
        self.assertEqual(result[9]["visibility"], "outside")
        self.assertEqual(result[-1]["reason"], "keep")

    def test_service_does_not_cross_a_cut_or_depend_on_a_single_shoe(self):
        unknown = person(100, deep=True, ball=True, number=None, direct=.92)
        server = dict(unknown, shoe=.95)
        for result in (evaluate([server]*4, cuts=[2]),
                       evaluate([unknown, server, unknown, unknown])):
            self.assertTrue(all(c["phase"] == "unknown" for c in result))

    def test_cli_preserves_input_and_checks_matching_times(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video, source, out = root/"video", root/"flow.csv", root/"new.csv"
            source.write_text("time_s,track_id,flow_motion,flow_x1,flow_y1,flow_x2,flow_y2\n"
                              "1.0,007,start,30,100,70,200\n1.2,008,start,40,100,80,200\n")
            cache = dict(schema="volleytag.dense-fused-candidates.v1", video=str(video),
                         times=[1., 1.2], candidate_sets=[[], []])
            trace = [person(30), person(40)]
            data = dict(groups=[[c] for c in trace], times=cache["times"], cuts=[],
                        trace=trace, size=(640, 360))
            with patch.object(ctx, "sample", return_value=data):
                args = video, cache, source, out, "near", None, None, None
                ctx.annotate(*args)
                self.assertEqual(data["cuts"], [1])
                with self.assertRaises(FileExistsError):
                    ctx.annotate(*args)
                with source.open() as inp, out.open() as result:
                    for original, row in zip(csv.DictReader(inp), csv.DictReader(result), strict=True):
                        self.assertEqual(original, {k: row[k] for k in original})
                        self.assertEqual(row["context_reason"], "keep")
                cache["times"] = [1., 1.3]
                with self.assertRaises(ValueError):
                    ctx.annotate(video, cache, source, root/"bad.csv", "near", None, None, None)
