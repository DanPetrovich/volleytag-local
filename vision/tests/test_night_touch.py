import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root/"vision"), str(root)]
import night_server as server
import night_touch as touch
import night_tracking as tracking
import night_worker as worker
from participation import review_data


def response(decision="yes", **changes):
    item = dict(id="r1", note="clear", touch=decision, time_s=None, identity=None, evidence=None)
    if decision == "yes":
        item.update(time_s=12., identity="number", evidence="contact")
    return dict(item, **changes)


def example():
    row = dict(id="r1", set=1, start=10., end=22., before=[3, 5], after=[4, 5],
               readings=[], decision="review", reason="uncertain")
    rows = [row, dict(row, id="r2", reason="boundary"),
            dict(row, id="r3", partial=True), dict(row, id="r4", gap=dict(start=2., end=3.)),
            dict(row, id="r5", reason="empty"), dict(row, id="r6", decision="keep", reason="paired"),
            dict(row, id="r7", decision="skip", reason="clear")]
    return dict(lock="original", rows=rows, video="/source.mp4", target="selection.json",
                title="Demo", report={})


class TouchOnly(unittest.TestCase):
    def setUp(self):
        self.source = example()
        self.row = self.source["rows"][0]
        self.results = [{"r1": response()}, {"r1": response(time_s=21., identity="continuous",
                                                          evidence="deflection")}]

    def test_two_contacts_can_be_far_apart(self):
        old = deepcopy(self.source)
        out = touch.supplement(self.source, self.results)
        self.assertEqual(self.source, old)
        self.assertEqual(out["rows"][1:], old["rows"][1:])
        self.assertEqual(out["rows"][0]["decision"], "keep")
        self.assertEqual(out["report"]["review"], dict(rallies=4, seconds=48.))
        self.assertEqual(out["touch"], dict(confirmed=["r1"], checked=1, before=5, both_no=[]))
        self.assertEqual([x["times"] for x in out["rows"][0]["readings"]], [[12.], [21.]])
        for key in ("target", "lock"):
            self.assertEqual(out[key], old[key])

    def test_no_and_unsure_cannot_drop_or_promote(self):
        for a in ("no", "unsure", "yes"):
            for b in ("no", "unsure"):
                data = touch.supplement(self.source, [{"r1": response(a)}, {"r1": response(b)}])
                self.assertEqual(data["rows"][0]["decision"], "review")
                self.assertEqual(data["touch"]["both_no"], ["r1"] if a == b == "no" else [])

    def test_bad_evidence_or_unexpected_keys_rejected(self):
        for change in (dict(id="r2"), dict(touch="unknown"), dict(note=""), dict(time_s=None),
                       dict(time_s=5.), dict(time_s=24.), dict(time_s=True), dict(time_s=float("nan")),
                       dict(action="serve"), dict(identity="shirt"), dict(evidence="jump")):
            with self.assertRaises(ValueError):
                touch.validate([self.row], [response(**change)])
        with self.assertRaises(ValueError):
            touch.validate([self.row], [response("no", time_s=11.)])
        for bad in ([], self.results[:1], [self.results[0], {}],
                    [self.results[0], dict(self.results[1], r2=response(id="r2"))]):
            with self.assertRaises(ValueError):
                touch.supplement(self.source, bad)

    def test_previous_actions_and_time_agreement_do_not_vote_twice(self):
        a = dict(status="likely", action="serve", time_s=12.)
        b = dict(status="likely", action="defense", time_s=21.)
        self.assertFalse(touch.two_votes([[a, b], []]))
        self.assertFalse(touch.two_votes([[a], [dict(b, status="check")]]))
        self.assertTrue(touch.two_votes([[a], [b]]))

    def test_guard_compares_against_auto_not_review_pool(self):
        out = touch.supplement(self.source, self.results)
        stats = touch.audit(self.source, out, {"r6", "r1"}, {"r5"})
        self.assertTrue(stats["safe"])
        self.assertEqual(stats["added"], ["r1"])
        self.assertFalse(stats["budget_ok"])
        bad = touch.audit(self.source, out, {"r6", "outside"}, {"r5"})
        self.assertFalse(bad["safe"])
        self.assertFalse(bad["precision_ok"])
        self.assertEqual(bad["false_additions"], ["r1"])
        self.assertEqual(bad["missed"], ["outside"])
        self.assertEqual(bad["marked"], 2)
        self.assertFalse(touch.audit(self.source, out, {"r6"}, {"r1"})["safe"])
        out["rows"][3]["decision"] = "skip"
        with self.assertRaises(ValueError):
            touch.audit(self.source, out, {"r6", "r1"}, set())

    def test_minimal_prompt(self):
        row = dict(self.row, journal="secret event", note="earlier note",
                   readings=[dict(note="private answer")], before=[4, 19])
        texts = [touch.question([row], "team description", fps) for fps in touch.READERS]
        self.assertNotEqual(*texts)
        for text in texts:
            self.assertIn("team description", text)
            for hidden in ("secret event", "earlier note", "private answer", "uncertain", "4, 19"):
                self.assertNotIn(hidden, text)

    def test_cache_scoped_to_view_hints_and_frozen_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            with (patch.object(touch.night_focus, "frames", return_value=[]) as frames,
                  patch.object(touch, "read_images", return_value=[response()]) as model):
                for only in (False, True):
                    result = touch.checks([self.row], None, "team", cache, "source", cached_only=only)
                    self.assertEqual(len(result), 2)
                for hints, version in (("other", "source"), ("team", "new")):
                    with self.assertRaises(ValueError):
                        touch.checks([self.row], None, hints, cache, version, cached_only=True)
                first = next(cache.glob("*.json"))
                worker.atomic(first, dict(item=response("no"), lock="changed"))
                with self.assertRaises(ValueError):
                    touch.checks([self.row], None, "team", cache, "source", cached_only=True)
                self.assertEqual(model.call_count, 2)
                self.assertEqual(frames.call_count, 2)

    def test_empty_archive_description_matches_each_original_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp).resolve()/"20261201-000000-00000000"
            job.mkdir()
            worker.atomic(job/"job.json", dict(hints=""))
            profile = job/"profile.json"
            worker.atomic(profile, {})
            args = ["night_touch.py", job.name, "--cached-only"]
            with (patch.object(worker, "QUEUE", job.parent), patch("os.umask"),
                  patch("builtins.print"), patch.object(sys, "argv", args),
                  patch.object(touch, "run", return_value={}) as run,
                  patch.object(touch, "replay_votes", return_value=[]) as replay):
                touch.main()
                run.assert_called_once_with(job/"morning", "", cached_only=True)
                args.extend(["--replay-profile", str(profile)])
                touch.main()
                replay.assert_called_once_with(job/"morning", {}, worker.DEFAULT)

    def test_publish_separate_page_without_touching_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.results[1]["r1"]["note"] = "</script><script>unexpected"
            names = ("selection.html", "selection.json", "tracking.html", "answers.json")
            for name in names:
                (path/name).write_text("unchanged")
            with (patch.object(touch, "verified_source", return_value=(self.source, None, "hash")),
                  patch.object(touch, "checks", return_value=self.results),
                  patch("participation.review_data", side_effect=[{}, self.source])):
                with self.assertRaises(ValueError):
                    touch.run(path, "team")
                self.assertFalse((path/"touch.html").exists())
                touch.run(path, "team")
            page = path/"touch.html"
            self.assertNotIn("</script><script>unexpected", page.read_text())
            self.assertEqual(review_data(page), touch.supplement(self.source, self.results))
            with self.assertRaises(ValueError):
                tracking.write_report(path, self.source, name="selection.html")
            for name in names:
                self.assertEqual((path/name).read_text(), "unchanged")

    def test_optional_worker_failure_and_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            worker.atomic(job/"state.json", dict(state="ready"))
            with patch.object(worker.subprocess, "run", side_effect=FileNotFoundError):
                worker.run_touch(job)
            self.assertTrue((job/"touch-error.json").is_file())
            self.assertEqual(worker.read(job/"state.json"), dict(state="ready"))
            prefix = "vision/runs/night-queue/20261201-000000-00000000/morning/"
            self.assertTrue(server.PRIVATE.fullmatch(prefix+"touch.html"))
            self.assertFalse(server.PRIVATE.fullmatch(prefix+"touch-checks/x.json"))
