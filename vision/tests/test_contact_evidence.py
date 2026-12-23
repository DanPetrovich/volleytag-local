"""Regression checks for optional night contact estimates."""

from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import contact_evidence as evidence
import night_contact as contact
from night_tracking import cache_file, signature


BOX = [150, 130, 250, 350]


def person(x, palm):
    joints = [[palm, y, .95] for y in (205, 186, 155) for _ in range(2)]
    return dict(box=[x-50, 130, x+50, 350], joints=joints)


def samples(*people, straight=False):
    return [dict(t=2+i*.04, people=list(people),
                 balls=[[200+i*6, 145-(i if straight else abs(i))*15, 22, .9]])
            for i in range(-16, 17)]


class ContactTests(unittest.TestCase):
    def test_all_block_hypotheses_including_replays_and_missing_tracks(self):
        rows = [dict(id="r1", start=1, end=9, decision="review"),
                dict(id="r2", start=10, end=15, decision="keep")]
        items = [dict(id="r1-1", rally="r1", t=2, block=True, block_score=0),
                 dict(id="r1-2", rally="r1", t=4, block=False),
                 dict(id="r2-1", rally="r2", t=11, block=False)]
        before = deepcopy((rows, items))

        def block(t):
            return dict(action="block", time_s=t, status="check")

        views = {"r1": [[], [], [block(4.05)]], "r2": [[], [], []]}
        pair = {"r1": dict(events=[block(2.1), block(6.1), block(6.3)])}
        plain = {"r1": dict(events=[block(6.25)])}
        review = contact.block_review(items, rows, views, [pair, plain])
        self.assertEqual((rows, items), before)
        self.assertEqual([x["id"] for x in review if x["block_review"]],
                         ["r1-1", "r1-2", "r1-b1", "r1-b2"])
        self.assertEqual(review[-1]["id"], "r2-1")
        self.assertEqual(review[1]["t"], 4)
        self.assertEqual(review[3]["block_votes"], [6.3, 6.25])
        self.assertTrue(review[2]["review_only"])
        self.assertTrue(contact.block_review(items, rows, views)[0]["block_review"])
        with self.assertRaises(ValueError):
            contact.block_review(items, rows, views, [{"r1": dict(events=[block(11)])}])

    def test_optional_views_are_cache_only(self):
        folder = Path("morning")
        self.assertEqual(contact.cached_checks(folder, None, None, False, False), [])
        row = dict(id="r1", decision="review", reason="uncertain")
        with (patch.object(contact, "read", return_value={"hints": "team"}),
              patch.object(contact, "review_data", return_value=dict(rows=[row])),
              patch.object(contact, "guided", return_value={}) as guided,
              patch.object(contact, "plain_control", return_value={}) as plain):
            self.assertEqual(contact.cached_checks(folder, "cache", "video", True, True), [{}, {}])
            for fn in (guided, plain):
                fn.assert_called_once_with([row], "video", "team", "cache", cached_only=True)

    def test_clock_origin(self):
        raw = (b'{"streams":[{"start_time":"1.08","r_frame_rate":"25","avg_frame_rate":"25"}],'
               b'"format":{"start_time":"1"}}')
        with patch("contact_evidence.subprocess.check_output", return_value=raw):
            fps, offset = evidence.movie_clock("source")
            self.assertEqual(fps, 25)
            self.assertAlmostEqual(offset, .08)
        with patch("contact_evidence.subprocess.check_output", return_value=raw.replace(b'"25"', b'"24"', 1)):
            with self.assertRaises(ValueError):
                evidence.movie_clock("source")

    def test_clock_only_for_legacy_and_no_merging_same_reader(self):
        original = [[dict(time_s=t, action="block") for t in (2, 2.2)], []]
        row = dict(readings=[dict(name="ИИ 1", times=[2, 2.2]), dict(name="По мячу · да", times=[2.1])])
        first, second = contact.proposal_groups(row, original, 25, False)
        self.assertEqual(first, dict(t=2.05, center=2.05, block=True, votes=[2, 2.1]))
        self.assertEqual(second["votes"], [2.2])
        first, second = contact.proposal_groups(row, original, 25, True)
        self.assertEqual(first["center"], 2.205)
        self.assertEqual(second["center"], 2.43)
        row["readings"][0]["times"].pop()
        with self.assertRaises(ValueError):
            list(contact.proposal_groups(row, original, 25, False))

    def test_no_loss_no_mutation(self):
        rows = [dict(id=f"r{i}", set=1, start=i, end=i+1, decision=decision,
                     readings=[] if decision == "skip" else [dict(name="Повтор", times=[i+.9])])
                for i, decision in enumerate(("keep", "review", "skip"))]
        original = deepcopy(rows)
        reader = Mock()
        with patch("night_contact.load_track", return_value={"samples": []}):
            items = contact.proposals(rows, {r["id"]: [[], []] for r in rows}, None, 25, True)
        out = contact.assess(reader, items, rows)
        reader.window.assert_not_called()
        self.assertEqual([x["time_s"] for x in out], [.9, 1.9])
        self.assertEqual([x["id"] for x in out], ["r0-1", "r1-1"])
        self.assertEqual(rows, original)
        self.assertEqual([x["decision"] for x in contact.timeline(rows)], ["keep", "review", "skip"])
        with self.assertRaises(ValueError):
            contact.assess(reader, items*2, rows)
        with self.assertRaises(ValueError):
            contact.assess(reader, items, rows*2)
        rows[2]["readings"] = [dict(name="Повтор", times=[2.5])]
        with self.assertRaisesRegex(ValueError, "skipped proposal"):
            contact.proposals([rows[2]], {"r2": [[], []]}, None, 25, True)

    def test_read_only_report_and_tracker_locks(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            row = dict(id="r1a", set=1, start=1, end=3, decision="review", before=[0, 0],
                       after=[0, 1], readings=[dict(name="ИИ 1", times=[2.])])
            data = dict(video="/source.mp4", target="selection.json", rows=[row], lock="v1")
            full = dict(data, rows=[dict(row, a=dict(events=[dict(time_s=2., action="block")]),
                                        b=None, slots=[], journal=["private"])])
            tag = '<script id="data" type="application/json">'
            (folder/"index.html").write_text(tag+contact.encode(full)+"</script>")
            extra = deepcopy(data)
            extra["rows"][0]["readings"].extend([dict(name="По игроку · да", times=[2.1]),
                                                 dict(name="По мячу · неясно", times=[])])
            source = tag+contact.encode(extra)+"</script>"
            (folder/"touch.html").write_text(source)
            (folder/"answers.json").write_text("unchanged")
            cache = folder/"tracker"/("a"*64)
            cache.mkdir(parents=True)
            path = cache_file(cache, row)
            track = dict(samples=[])
            lock = signature([cache.name, path.name, track])
            path.write_text(contact.encode(dict(track=track, lock=lock)))
            reader = Mock(fps=25, offset=0.)
            with (patch.object(contact, "verified_source", return_value=(data, Path("video"), "hash")),
                  patch.object(contact, "Extractor", return_value=reader),
                  patch.object(contact, "strip", return_value=[])):
                dest = contact.run(folder, touch=True)
                self.assertEqual(dest, contact.run(folder, touch=True))
                report = contact.review_data(dest)
                self.assertNotIn("private", dest.read_text())
                self.assertEqual(report["timeline"], contact.timeline([row]))
                self.assertEqual(report["items"][0]["votes"], [2., 2.1])
                self.assertEqual(report["items"][0]["block_hint"], "review")
                self.assertEqual((folder/"answers.json").read_text(), "unchanged")
                self.assertEqual((folder/"touch.html").read_text(), source)
                with self.assertRaises(ValueError):
                    contact.save_report(dest, "different")
                path.write_text(contact.encode(dict(track=track, lock="changed")))
                with self.assertRaises(ValueError):
                    contact.run(folder, touch=True)
                (folder/"tracker"/("b"*64)).mkdir()
                with self.assertRaises(ValueError):
                    contact.tracker_cache(folder, None)
                self.assertEqual(contact.tracker_cache(folder, cache.name), cache)
                (folder/"touch.html").write_text(source.replace("ИИ 1", "ИИ 2"))
                with self.assertRaises(ValueError):
                    contact.source_data(folder, True)

    @unittest.skipUnless(find_spec("numpy"), "numeric video dependencies")
    def test_direction_change_and_competing_hands(self):
        own, rival = person(200, 200), person(290, 200)
        hit = evidence.estimate(samples(own), 1.90, BOX, True)
        self.assertEqual(hit["time_s"], 2)
        self.assertEqual(hit["block_hint"], "priority")
        many = evidence.estimate(samples(rival, own), 1.90, BOX, True)
        self.assertLess(many["block_score"], hit["block_score"])
        for frames, track in [(samples(person(200, 315), rival), []),
                              (samples(own), [{"t": 2, "box": None}]),
                              (samples(), []), (samples(own, straight=True), [])]:
            x = evidence.estimate(frames, 1.90, BOX, True, track)
            self.assertEqual(x["block_hint"], "review")
        self.assertFalse(x["refined"])
        self.assertEqual(x["time_s"], 1.90)

    @unittest.skipUnless(find_spec("numpy"), "numeric video dependencies")
    def test_never_move_to_neighbor(self):
        row = dict(start=1, end=1.95, id="r1")
        item = dict(id="r1-1", rally="r1", center=1.90, t=1.90, block=True, box=BOX, track=[])
        reader = Mock()
        reader.window.return_value = samples(person(200, 200))
        result, = contact.assess(reader, [item], [row])
        self.assertEqual(result["time_s"], 1.90)
        self.assertFalse(result["refined"])
        self.assertEqual(result["block_hint"], "review")
