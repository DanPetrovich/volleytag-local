import os
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root/"vision"), str(root)]
import night_server as server
import night_tracker as tracker
import night_tracking as tracking
import night_worker as worker
from participation import review_data


def sample(t=2., supported=True):
    return dict(t=t, box=[140, 50, 180, 170], supported=supported, peer=[200, 80, 260, 200])


def track():
    return dict(width=800, height=450, samples=[sample(), sample(2.25, False)])


event = dict(action="serve", status="likely", time_s=2.)


def selection():
    rows = []
    for i, (decision, reason) in enumerate((
        ("review", "uncertain"), ("review", "boundary"), ("review", "empty"),
        ("keep", "paired"), ("skip", "clear"), ("review", "uncertain")
    ), 1):
        rows.append(dict(id=f"r{i}", start=1., end=5., set=1, decision=decision, reason=reason,
                         readings=[], partial=i == 6))
    return dict(rows=rows, lock="base", title="Game", report={}, target="selection.json")


class NightTracking(unittest.TestCase):
    def setUp(self):
        self.base = selection()
        self.views = {r["id"]: [[event], [], []] for r in self.base["rows"]}
        self.checks = {"r1": dict(id="r1", events=[event], note="independent")}
        self.tracks = {k: track() for k in self.views}

    def supplement(self):
        return tracking.supplement(self.base, self.views, self.checks, self.tracks)

    def test_strictly_additive_and_legacy_answers_still_apply(self):
        before = deepcopy(self.base)
        report = self.supplement()
        self.assertEqual(self.base, before)
        self.assertEqual(report["tracking"]["confirmed"], ["r1"])
        self.assertEqual(report["report"]["review"]["rallies"], 3)
        self.assertEqual([r["decision"] for r in report["rows"]],
                         ["keep", "review", "review", "keep", "skip", "review"])
        self.assertEqual(report["lock"], self.base["lock"])
        self.assertEqual(report["target"], self.base["target"])
        self.assertEqual(report["rows"][0]["tracking"][0][1], [280, 100, 360, 340])
        self.assertIsNone(report["rows"][0]["tracking"][1][1])
        self.assertEqual(report["rows"][0]["tracking"][1][2], [400, 160, 520, 400])

    def test_no_negative_read_or_detection_can_exclude_a_rally(self):
        for events in ([], [dict(event, status="check")], [dict(event, time_s=4.5)],
                       [dict(event, action="block")]):
            self.checks["r1"]["events"] = events
            self.assertEqual(self.supplement()["rows"][0]["decision"], "review")
        self.checks["r1"]["events"] = [event]
        self.tracks["r1"]["samples"][0]["supported"] = False
        disputed = self.supplement()["rows"][0]
        self.assertEqual(disputed["decision"], "review")
        self.assertEqual(disputed["alternatives"], [2.])
        self.assertFalse(tracking.confirmed([[], [], []], self.checks["r1"], track()))

    def test_incomplete_or_wrong_result_fails_closed(self):
        for data in (self.tracks, self.views, self.checks):
            saved = data.pop("r1")
            with self.assertRaises(ValueError):
                self.supplement()
            data["r1"] = saved
        self.checks["r1"]["id"] = "r4"
        with self.assertRaises(ValueError):
            self.supplement()

    def test_court_consensus_and_archive_shoes(self):
        views = {"1": 1, "2": 1, "3": 2, "4": 2}
        guesses = [dict(id=k, side="near" if v == 1 else "far", net=[20, 200, 620, 200])
                   for k, v in views.items()]
        profile = tracking.camera_profile(views, guesses, False)
        self.assertFalse(profile["orange"])
        self.assertEqual(tracker.profile_geometry(profile, 1280, 720, 2),
                         ("far", (320., 400., 960., 400.), None))
        for bad in (dict(side="far"), dict(side="unknown"), dict(net=[0, 120, 600, 120]),
                    dict(net=[100, 200, 180, 200]), dict(id="2"), dict(net=[0, 200, 700, 200])):
            with self.assertRaises(ValueError):
                tracking.camera_profile(views, [dict(guesses[0], **bad), *guesses[1:]], True)

    def test_check_both_selection_versions_before_sending_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp).resolve()
            morning, revised = job/"morning", job/"recovered"
            morning.mkdir()
            revised.mkdir()
            (morning/"forecast.json").touch()
            forecast = dict(video=str(job/"source.mp4"), video_sha256="video")
            source = dict(self.base, video="/"+forecast["video"],
                          target=str(morning/"selection.json"),
                          lock=tracking.signature(["forecast", self.base["rows"]]))
            extra = dict(source, target=str(revised/"selection.json"),
                         lock=tracking.signature([source["lock"], source["rows"]]))
            with (patch.object(tracking, "snapshot", return_value=(forecast, "forecast")),
                  patch.object(tracking, "review_data",
                               side_effect=lambda path: source if path.parent == morning else extra),
                  patch.object(tracking, "calibrate") as send):
                self.assertEqual(tracking.verified_source(morning)[0], source)
                self.assertEqual(tracking.verified_source(revised)[0], extra)
                for data in (source, extra):
                    saved = data["lock"]
                    data["lock"] = "invalid"
                    with self.assertRaises(ValueError):
                        tracking.inputs(revised, None, orange=True)
                    data["lock"] = saved
                extra["target"] = source["target"]
                with self.assertRaises(ValueError):
                    tracking.inputs(revised, None, orange=True)
                send.assert_not_called()

    def test_template_only_track_is_not_an_identity_anchor(self):
        box = {"box": [100, 80, 150, 200]}
        with patch.object(tracker.pair, "track", return_value=[
                dict(person=box, peer=None, status="projected")]):
            results = list(tracker.solve([1.], [[]], [[]], (800, 450), [None]))
            self.assertFalse(results[0]["supported"])

    def test_prompt_excludes_answers_and_cached_scores(self):
        row = dict(self.base["rows"][0], journal="private-label",
                   readings=[{"note": "prior-judgment"}], before=[12, 14])
        prompt = tracking.prompt([row], "team description")
        self.assertIn("team description", prompt)
        for word in ("private-label", "prior-judgment", "12, 14", "uncertain"):
            self.assertNotIn(word, prompt)

    def test_resumption_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            row = self.base["rows"][0]
            with patch.object(tracker, "track", return_value=track()) as infer:
                for _ in range(2):
                    tracking.infer([row], None, {}, cache, object())
                infer.assert_called_once()
            self.assertEqual(tracking.load_track(cache, row), track())
            path = tracking.cache_file(cache, row)
            # Starts within the leading padding decode the identical source frames.
            self.assertEqual(path, tracking.cache_file(cache, dict(row, start=1.5)))
            self.assertNotEqual(path, tracking.cache_file(cache, dict(row, start=2.5)))
            worker.atomic(path, dict(lock="old", track=track()))
            with self.assertRaises(ValueError):
                tracking.load_track(cache, row)

    def test_optional_plain_control_cannot_affect_decisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            row = self.base["rows"][0]
            self.tracks["r1"]["samples"][0]["supported"] = False
            with (patch.object(tracker, "track", return_value=self.tracks["r1"]),
                  patch.object(tracking, "pages", return_value=[]) as render,
                  patch("night_reader.read_images", return_value=list(self.checks.values())) as reader):
                tracking.infer([row], None, {}, cache, object())
                with self.assertRaises(ValueError):
                    tracking.plain_control([row], None, "team", cache, cached_only=True)
                for cached in (False, True):
                    result = tracking.plain_control([row], None, "team", cache, cached_only=cached)
                reader.assert_called_once()
                render.assert_called_once()
                self.assertFalse(render.call_args.kwargs["overlay"])
                self.assertTrue(tracking.confirmed(self.views["r1"], result["r1"],
                                                   self.tracks["r1"], require_support=False))
                self.assertEqual(self.supplement()["tracking"]["confirmed"], [])

    def test_new_page_only_and_no_untrusted_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("selection.html", "selection.json"):
                (folder/name).write_text("unchanged")
            self.checks["r1"]["note"] = "</script><script>unexpected"
            data = self.supplement()
            tracking.write_report(folder, data)
            self.assertEqual(review_data(folder/"tracking.html"), data)
            self.assertNotIn(self.checks["r1"]["note"], (folder/"tracking.html").read_text())
            for name in ("selection.html", "selection.json"):
                self.assertEqual((folder/name).read_text(), "unchanged")

    def test_opt_in_and_safe_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            here = os.getcwd()
            os.chdir(tmp)
            try:
                video = worker.ROOT/"demo"/"source.mp4"
                video.parent.mkdir(parents=True)
                video.write_bytes(b"movie")
                job = worker.enqueue(video, "match", tracking=True, orange=False)
                config = worker.read(job/"job.json")
                self.assertEqual(config["tracking"], dict(orange=False))
                worker.atomic(job/"state.json", dict(state="ready"))
                with patch.object(worker.subprocess, "run", side_effect=FileNotFoundError):
                    worker.run_tracking(job)
                self.assertTrue((job/"tracking-error.json").is_file())
                self.assertEqual(worker.read(job/"state.json"), dict(state="ready"))
                self.assertTrue(server.PRIVATE.fullmatch(str(job/"recovered/tracking.html")))
                self.assertFalse(server.PRIVATE.fullmatch(str(job/"morning/tracker/key.json")))
                self.assertFalse(server.PRIVATE.fullmatch(str(job/"tracking.lock")))
            finally:
                os.chdir(here)
