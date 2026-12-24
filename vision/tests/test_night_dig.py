import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import night_dig as dig
import night_quality as quality
from action_draft import RESULTS


def game():
    event = dict(action="defense", time_s=11., result="in_play", reserve=False,
                 uncertain=False, pending=False, note="previous verdict", votes=["positive"])
    proposals = [event, dict(event, time_s=15., action="freeball", result=None, pending=True),
                 dict(event, reserve=True), dict(event, action="reception"),
                 dict(event, action="cover"), dict(event, action="free_return")]
    return dict(video="/private%20movie.mp4", lock="original", title="</script>",
                rows=[dict(id="r1", set=1, start=10., end=16., proposals=proposals)])


def observation(source="strike", delivery="attackable", options="unknown"):
    return dict(source=source, delivery=delivery, options=options, note="visible contact")


class LiveBall(unittest.TestCase):
    def setUp(self):
        self.item, self.other = dig.candidates(game())

    def test_isolate_nonreserve_live_balls_even_when_grade_unknown(self):
        self.assertEqual(self.item["time_s"], 11.)
        self.assertTrue(self.other["pending"])
        self.assertIsNone(self.other["result"])
        self.assertNotIn("votes", self.item)
        self.assertNotIn("note", self.item)

    def test_window_does_not_cross_either_boundary(self):
        self.assertEqual(dig.window(self.item), (10., 15.))
        self.assertEqual(dig.window(self.other), (12.9, 16.))
        with patch.object(dig.subprocess, "run") as process:
            for t in (9, 10, 17):
                self.assertFalse(dig.sheet(None, None, dict(self.item, time_s=t)))
            self.assertFalse(dig.sheet(None, None, dict(self.item, start=10.8, end=11.2)))
            process.assert_not_called()

    def test_distinguish_tip_from_return_and_keep_result_scales_separate(self):
        for source in ("strike", "tip", "return"):
            action = "freeball" if source == "return" else "defense"
            for delivery, options, defense, freeball in (
                    ("target", "all", "perfect", "perfect"),
                    ("target", "multiple", "perfect", "positive"),
                    ("target", "unknown", "perfect", None),
                    ("attackable", "deep", "positive", "limited"),
                    ("attackable", "single", "positive", "negative"),
                    ("attackable", "unknown", "positive", None),
                    ("scramble", "unknown", "in_play", None),
                    ("overpass", "unknown", "overpass", "overpass"),
                    ("error", "unknown", "error", "error"),
                    ("unknown", "unknown", None, None)):
                with self.subTest(source=source, delivery=delivery, options=options):
                    row = dig.assessment(self.item, observation(source, delivery, options))
                    self.assertEqual(row["suggested_action"], action)
                    grade = freeball if source == "return" else defense
                    self.assertEqual(row["suggested_result"], grade)
                    if grade:
                        self.assertIn(grade, RESULTS[action])
                    self.assertEqual(row["result"], "in_play")
                    if source == "return":
                        self.assertEqual(row["state"], "type")

    def test_abstain_without_contact_or_source(self):
        for item, source in ((dict(self.item, uncertain=True), "strike"),
                             (self.item, "other"), (self.item, "unknown")):
            row = dig.assessment(item, observation(source, "error"))
            self.assertEqual(row["state"], "unclear")
            self.assertIsNone(row["suggested_action"])
            self.assertIsNone(row["suggested_result"])
        self.assertEqual(dig.assessment(self.other, observation("return"))["state"], "ungraded")

    def test_invalid_evidence(self):
        for obs in (None, {}, observation("serve"), observation(delivery="maybe"),
                    observation(options="no"), observation(delivery="target", options="deep"),
                    observation(delivery="error", options="all"), dict(observation(), note=" "),
                    dict(observation(), result="perfect")):
            with self.subTest(obs=obs), self.assertRaises(ValueError):
                dig.assessment(self.item, obs)


@patch.object(quality, "local")
class DigReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()/"packet"
        self.game = game()

    def test_replay_cache_and_disagreement_page(self, local):
        original = deepcopy(self.game)

        def render(video, image, item):
            image.write_text(str(item["time_s"]))
            return True

        with patch.object(dig, "sheet", side_effect=render) as sheets:
            packet = dig.prepare(self.game, self.folder)
            self.assertEqual(dig.prepare(self.game, self.folder), packet)
            self.assertEqual(sheets.call_count, 2)
        reader = Mock(side_effect=[[observation()], [], [observation("tip", "unknown")]])
        with self.assertRaises(ValueError):
            dig.review(packet, self.folder, reader)
        self.assertFalse((self.folder/"dig.json").exists())
        rows = dig.review(packet, self.folder, reader)
        self.assertEqual([x["state"] for x in rows], ["grade", "type"])
        self.assertEqual(dig.review(packet, self.folder, None), rows)
        self.assertEqual(reader.call_count, 3)
        for files, prompt in (c.args for c in reader.call_args_list):
            self.assertEqual(len(files), 1)
            for hidden in ("previous verdict", "original", "in_play", "freeball", "r1", "private movie"):
                self.assertNotIn(hidden, prompt)
        with patch.object(dig, "local", side_effect=lambda path, *args: str(path)):
            reports = [(self.game, rows)]
            path = dig.build_page(reports, self.folder)
            self.assertEqual(path, dig.build_page(reports, self.folder))
            self.assertIn("/private%20movie.mp4", path.read_text())
            self.assertNotIn('"title":"</script>', path.read_text())
            self.assertNotIn("previous verdict", path.read_text())
            with self.assertRaises(ValueError):
                dig.build_page([(self.game, rows[::-1])], self.folder)
        self.assertEqual(self.game, original)

    def test_skip_missing_and_matching_cases(self, local):
        with patch.object(dig, "sheet", return_value=False):
            packet = dig.prepare(self.game, self.folder)
        rows = dig.review(packet, self.folder, None)
        rows[0] = dig.assessment(packet["entries"][0]["item"], observation("strike", "scramble"))
        self.assertEqual([x["state"] for x in rows], ["agree", "unclear"])
        with patch.object(dig, "local", side_effect=lambda path, *args: str(path)):
            self.assertIsNone(dig.build_page([(self.game, rows)], self.folder))

    def test_prepare_only_by_default(self, local):
        args = ["night_dig", "input", str(self.folder)]
        with patch.object(sys, "argv", args), patch.object(dig, "load_forecast", return_value=self.game), \
                patch.object(dig, "sheet", return_value=False), patch.object(dig, "review") as review, \
                patch("builtins.print"), patch.object(dig.os, "umask"):
            dig.main()
            review.assert_not_called()
            self.assertTrue((self.folder/"packet.json").is_file())
