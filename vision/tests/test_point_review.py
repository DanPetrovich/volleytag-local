import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import point_review as points


def candidate(rally="r1", human=None, ai=None):
    return dict(rally=rally, human=human, ai=ai, focus=15)


def game(*items):
    return dict(title="Game", video="/vision/runs/demo/game.mp4",
                rows=[dict(id="r1", set=1, start=10, end=17)],
                checks={"log": {"draft": {"items": list(items)}, "all": {"items": []}}})


KILL = dict(action="attack", result="kill")
ACE = dict(action="serve", result="ace")


class PointReviewTests(unittest.TestCase):
    def test_same_rally_point_on_another_contact_is_not_a_gap(self):
        rows = [candidate(ai=KILL), candidate(human=KILL)]
        self.assertEqual(points.discrepancies([game(*rows)]), [])

    def test_only_disputed_points_and_separate_games(self):
        games = [game(candidate(human=ACE, ai=dict(action="serve", result=None))),
                 game(candidate(ai=KILL)), game(candidate(human=dict(action="attack", result="error"))),
                 game(candidate(rally=None, human=KILL))]
        games[0]["notes"] = {"r1": [14.5, "spoiler"]}
        queue = points.discrepancies(games)
        self.assertEqual([x["key"] for x in queue], ["0-r1", "1-r1"])
        self.assertEqual([x["focus"] for x in queue], [14.5, 15])
        self.assertNotIn("spoiler", str(queue))
        self.assertTrue(all("human" not in x and "ai" not in x for x in queue))

    def test_invalid_video_and_times(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = game(candidate(ai=KILL))
            bad["rows"][0]["end"] = 4
            with self.assertRaises(ValueError):
                points.discrepancies([bad])
            bad = game(candidate(ai=KILL))
            bad["video"] = "/outside.mp4"
            with patch.object(points, "local"), self.assertRaises(ValueError):
                points.build_points([bad], Path(tmp))

    def test_separate_empty_state_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(points, "local", side_effect=lambda p, *args: str(p)):
            folder = Path(tmp)
            data = [game(candidate(human=ACE))]
            (folder/"answers.json").write_text("unchanged")
            page = points.build_points(data, folder).read_text(encoding="utf-8")
            path = folder/"point-answers.json"
            state = json.loads(path.read_bytes())
            self.assertEqual(state["answers"], {})
            self.assertEqual(state["revision"], 0)
            self.assertIn(state["batch"], page)
            self.assertNotIn("__QUEUE__", page)
            path.write_text("existing answer")
            with self.assertRaises(FileExistsError):
                points.build_points(data, folder)
            self.assertEqual(path.read_text(), "existing answer")
            self.assertEqual((folder/"answers.json").read_text(), "unchanged")


if __name__ == "__main__":
    unittest.main()
