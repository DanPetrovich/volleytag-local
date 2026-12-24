import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import night_quality as quality


def game():
    event = dict(action="reception", time_s=11., result="positive", reserve=False,
                 uncertain=False, pending=False, note="previous verdict", votes=["positive"])
    proposals = [event, dict(event, time_s=15., result="perfect", pending=True),
                 dict(event, reserve=True), dict(event, action="freeball"),
                 dict(event, result=None), dict(event, result="limited")]
    return dict(video="/private%20movie.mp4", lock="source",
                rows=[dict(id="r1", set=1, start=10., end=19., proposals=proposals)])


def observation(**changes):
    return dict({"release": 12.5, "delivery": "target", "options": "full", "note": "center ready"},
                **changes)


class SetterCheck(unittest.TestCase):
    def setUp(self):
        self.game = game()
        self.item, self.other = quality.candidates(self.game)

    def test_limit_to_draft_receptions_with_known_top_grade(self):
        self.assertEqual(self.item["time_s"], 11.)
        self.assertTrue(self.other["pending"])
        self.assertNotIn("votes", self.item)
        self.assertNotIn("note", self.item)

    def test_evidence_and_uncertain_contact(self):
        for delivery, options, grade in (
                ("target", "full", "perfect"), ("target", "reduced", "positive"),
                ("adjusted", "reduced", "positive"), ("adjusted", "full", None),
                ("unknown", "reduced", None), ("target", "unknown", None)):
            proof = observation(delivery=delivery, options=options)
            result = quality.assessment(self.item, proof)
            self.assertEqual(result["suggestion"], grade)
            self.assertEqual(result["result"], "positive")
            self.assertIsNone(quality.assessment(dict(self.item, uncertain=True), proof)["suggestion"])

    def test_invalid_or_late_evidence(self):
        for change in (dict(release=None), dict(release=11), dict(release=14.2),
                       dict(release=True), dict(release=float("nan")), dict(options="maybe"),
                       dict(delivery="far"), dict(note=" "), dict(result="perfect")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                quality.assessment(self.item, observation(**change))
        with self.assertRaises(ValueError):
            quality.assessment(dict(self.item, end=12.), observation())
        with self.assertRaises(ValueError):
            quality.assessment(dict(self.item, result="error"), observation())

    def test_no_second_touch_window(self):
        with patch.object(quality.subprocess, "run") as process:
            self.assertFalse(quality.sheet(None, None, 18.9, 19.))
            process.assert_not_called()


def sheet(video, image, time, end):
    image.write_text(str(time))
    return True


@patch.object(quality, "local")
class PacketCheck(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()/"packet"
        self.game = game()

    def test_masking_and_reuse(self, local):
        original = deepcopy(self.game)
        with patch.object(quality, "sheet", side_effect=sheet) as render:
            packet = quality.prepare(self.game, self.folder)
            self.assertEqual(render.call_count, 2)
            self.assertEqual(render.call_args.args[0], Path("private movie.mp4"))
            self.assertEqual(quality.prepare(self.game, self.folder), packet)
            self.assertEqual(render.call_count, 2)
        reader = Mock(side_effect=[[observation()], [observation(release=16.)]])
        result = quality.review(packet, self.folder, reader)
        self.assertEqual([x["state"] for x in result], ["disagree", "agree"])
        for files, prompt in (c.args for c in reader.call_args_list):
            self.assertEqual(len(files), 1)
            for hidden in ("previous verdict", "positive", "perfect", "r1", "source"):
                self.assertNotIn(hidden, prompt)
        self.assertEqual(quality.review(packet, self.folder, reader), result)
        self.assertEqual(reader.call_count, 2)
        self.assertEqual(self.game, original)

    def test_incomplete_response_then_resume(self, local):
        with patch.object(quality, "sheet", side_effect=sheet):
            packet = quality.prepare(self.game, self.folder)
        reader = Mock(side_effect=[[observation()], [], [observation(release=16.)]])
        with self.assertRaises(ValueError):
            quality.review(packet, self.folder, reader)
        self.assertFalse((self.folder/"quality.json").exists())
        self.assertEqual(len(quality.review(packet, self.folder, reader)), 2)
        self.assertEqual(reader.call_count, 3)

    def test_short_window_never_sent(self, local):
        with patch.object(quality, "sheet", return_value=False):
            packet = quality.prepare(self.game, self.folder)
        reader = Mock()
        result = quality.review(packet, self.folder, reader)
        self.assertTrue(all(x["state"] == "unclear" for x in result))
        reader.assert_not_called()

    def test_reject_forecast_and_image_changes(self, local):
        with patch.object(quality, "sheet", side_effect=sheet):
            packet = quality.prepare(self.game, self.folder)
        with self.assertRaises(ValueError):
            quality.prepare(dict(self.game, lock="different"), self.folder)
        (self.folder/"001.jpg").write_text("different")
        with self.assertRaises(ValueError):
            quality.prepare(self.game, self.folder)
        reader = Mock()
        with self.assertRaises(ValueError):
            quality.review(packet, self.folder, reader)
        reader.assert_not_called()
