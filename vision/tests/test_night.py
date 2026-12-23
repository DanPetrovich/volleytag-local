import json
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import urlencode

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root), str(root/"vision")]
import night_server as server
import night_worker as worker
import night_reader as reader
import night_focus
import score_gaps
import export_paired_reel as reel


def rally(i):
    event = dict(action="serve", result="in_play", status="likely", grade_status="likely",
                 time_s=20*i+1, x=250, y=270, note="Serve")
    return dict(set=1,start=20*i+1,end=20*i+8,before=[i,0],after=[i+1,0],
                scorer="team", events=[event], note="Won")


class NightQueue(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir,Path.cwd())
        os.chdir(temp.name)
        self.video = worker.ROOT/"demo"/"source.mp4"
        self.video.parent.mkdir(parents=True)
        self.video.write_bytes(b"test media")
        self.job = worker.enqueue(self.video, "A < B")
        self.parts = [self.job/"part-000",self.job/"part-001"]
        for i,p in enumerate(self.parts):
            p.mkdir()
            for side in "ab":
                (p/(side+".json")).write_text(json.dumps([rally(i)]))

    def test_only_direct_public_video_identifiers(self):
        valid = "https://vkvideo.ru/video-123_456"
        self.assertEqual(worker.url(valid+"?list=demo"),valid)
        for link in ("file:///demo", "https://example.org", valid+"/other", "https://vk.com@invalid/video1_2"):
            with self.assertRaises(ValueError):
                worker.url(link)
        self.assertEqual(worker.enqueue(self.video,"Once"),self.job)
        self.assertIn("A &lt; B", server.dashboard())

    def test_orange_shoes_are_a_positive_cue_for_new_jobs_only(self):
        hints = worker.read(self.job/"job.json")["hints"]
        self.assertEqual(hints, worker.DEFAULT)
        self.assertIn("оранжевые", hints)
        self.assertIn("№57", hints)
        self.assertIn("стопы скрыты", hints)
        self.assertIn("В своей команде только №51", hints)
        self.assertIn("При потере", hints)
        self.assertLessEqual(len(hints), 450)
        for prompt in [reader.instruction(0, 10, hints),
                       score_gaps.instruction(dict(set=2, start=0, end=10), hints),
                       *(night_focus.instruction([], hints, fps) for fps in (3, 4))]:
            self.assertEqual(prompt.count(worker.ORANGE_HINT), 1)
        old = worker.enqueue("https://vkvideo.ru/video-123_432", "Archive", "Белая обувь")
        self.assertEqual(worker.enqueue("https://vkvideo.ru/video-123_432", "Again"), old)
        self.assertEqual(worker.read(old/"job.json")["hints"], "Белая обувь")

    def test_queue_form_stores_selected_appearance_and_focus(self):
        page = server.dashboard()
        self.assertIn('name="orange" value="yes" checked', page)
        self.assertIn('name="touch" value="yes">', page)
        self.assertIn(worker.BASE_HINTS, page)
        self.assertNotIn(worker.ORANGE_HINT, page)
        for orange in (True, False):
            source = f"https://vkvideo.ru/video-123_9{int(orange)}"
            fields = dict(title="Игра", url=source, hints="Дальняя сторона", focus="yes")
            if orange:
                fields["orange"] = "yes"
                fields.update(tracking="yes", touch="yes")
            raw = urlencode(fields).encode()
            handler = object.__new__(server.Handler)
            handler.path = "/queue"
            handler.server = type("Server", (), {"server_port": 18765})()
            handler.headers = {"Origin": "http://localhost:18765", "Host": "localhost:18765",
                               "Content-Length": str(len(raw))}
            handler.rfile = io.BytesIO(raw)
            with patch.object(handler, "send_response") as response, \
                    patch.object(handler, "send_header"), patch.object(handler, "end_headers"):
                handler.do_POST()
            response.assert_called_once_with(303)
            job = next(worker.read(f) for f in worker.QUEUE.glob("*/job.json")
                       if worker.read(f)["source"] == source)
            self.assertTrue(job["focus"])
            self.assertEqual(job.get("touch", False), orange)
            self.assertEqual("tracking" in job, orange)
            self.assertEqual(job["hints"], fields["hints"] + (" "+worker.ORANGE_HINT if orange else ""))

    def test_cli_custom_description_and_archive_override(self):
        for i, (args, expected) in enumerate([([], worker.DEFAULT), (["--no-orange"], worker.BASE_HINTS),
                                              (["--hints", "Старая игра"], "Старая игра")]):
            url = f"https://vkvideo.ru/video-123_8{i}"
            with patch.object(sys, "argv", ["worker", "queue", url, "--title", "Test", *args]), \
                    patch("builtins.print") as saved, patch.object(os, "umask"):
                worker.main()
            self.assertEqual(worker.read(saved.call_args.args[0]/"job.json")["hints"], expected)

    def test_gate_requires_contact_and_consistent_scores(self):
        rows = [rally(i) for i in range(4)]
        self.assertTrue(worker.gate(rows,rows)["passed"])
        self.assertFalse(worker.gate(rows,rows[:2])["passed"])
        self.assertFalse(worker.gate(rows,[dict(x,events=[]) for x in rows])["passed"])
        self.assertFalse(worker.gate([],[])["passed"])
        parts = reader.intervals(3045.12)
        self.assertEqual(parts[-1][-1],3045.12)
        self.assertTrue(all(a[-1]==b[0]for a,b in zip(parts,parts[1:])))

    def test_no_model_calls_when_queue_empty_or_job_finished(self):
        worker.atomic(self.job/"state.json",dict(state="ready"))
        with patch.object(worker,"run_job") as run:
            worker.drain()
            worker.drain(self.job.name)
            run.assert_not_called()

    def test_deduplicate_shared_serve_and_flag(self):
        (self.parts[1]/"a.json").write_text(json.dumps([rally(0),rally(1)]))
        rows, warnings = worker.join(self.parts,"a",90)
        self.assertEqual((len(rows), len(warnings)),(2,1))
        self.assertTrue(rows[0]["review"])
        (self.parts[1]/"a.json").write_text(json.dumps([dict(rally(0),start=6,events=[])]))
        with self.assertRaises(ValueError):
            worker.join(self.parts,"a",90)

    def test_freeze_and_validate_saved_decisions(self):
        worker.fetch(self.job,str(self.video))
        dest = worker.assemble(self.job,self.parts,90)
        worker.render(dest,"Play")
        data = server.review_data(dest/"index.html")
        votes = dict(lock=data["lock"],kind="volleytag.paired-decisions",schema_version=1,
                     answers={"r1.1":"a","r2.1":"attack/kill","r2.winner":"player"})
        server.validate_answers(data,votes)
        self.assertTrue(server.PRIVATE.fullmatch(data["target"]))
        self.assertIsNone(server.PRIVATE.fullmatch(str(self.job/"job.json")))
        for bad in [dict(lock="other"),dict(answers={"r1.1":"attack/ace"}),
                    dict(answers={"r1.1":"h"}),dict(answers={"r9.1":"none"}),dict(review_seconds=-1)]:
            with self.assertRaises(ValueError):
                server.validate_answers(data,{**votes,**bad})
        self.assertEqual(worker.assemble(self.job,self.parts,90),dest)

    def test_replay_uses_only_the_current_match_appearance(self):
        hints = "№51, белая обувь"
        for fps in (3, 4):
            prompt = night_focus.instruction([], hints, fps)
            self.assertIn(hints, prompt)
            self.assertNotIn("розов", prompt)
            self.assertIn(worker.DEFAULT, night_focus.instruction([], worker.DEFAULT, fps))

    def test_replay_is_a_separate_ungraded_suggestion(self):
        for side in "ab":
            (self.parts[0]/(side+".json")).write_text(json.dumps([dict(rally(0),review=True,events=[])]))
        worker.fetch(self.job,str(self.video))
        dest = worker.assemble(self.job,self.parts,90)
        data,lock = worker.snapshot(dest)
        rows = [dict(id="r1",note="Server",events=[dict(action="serve",time_s=1,status="likely")])]
        with patch.object(night_focus,"frames",return_value=["test"]), \
             patch.object(night_focus,"read_images",return_value=rows) as model:
            replay = night_focus.review(dest,"",self.job/"focus")
            self.assertEqual(replay,night_focus.review(dest,"",self.job/"focus"))
            model.assert_called_once()
        stats = worker.render(dest,"Demo", replay=replay)
        self.assertEqual(stats["union"]["rallies"],1)
        self.assertEqual(stats["replay"],dict(checked=1,found=1))
        d = server.review_data(dest/"index.html")
        slot = d["rows"][0]["slots"][0]
        self.assertIsNone(slot["zoom"]["result"])
        self.assertEqual(slot["zoom"]["action"],"serve")
        self.assertIn("Повтор",reel.describe(slot,{}))
        self.assertEqual(worker.snapshot(dest),(data,lock))
        self.assertEqual(len(reel.chapters(data["rows"])),1)
        reel.add_replays(data["rows"],replay)
        self.assertEqual(len(reel.chapters(data["rows"])),2)
        with self.assertRaises(ValueError):
            night_focus.validate_batch(data["rows"][:1],[dict(rows[0],id="r2")])
        with self.assertRaises(ValueError):
            night_focus.validate_batch(data["rows"][:1],[dict(rows[0],events=[dict(
                action="serve",status="likely",time_s=30)])])
        with self.assertRaises(ValueError):
            worker.render(dest,"Demo",journal=self.video,replay=replay)

    def test_pilot_stops_before_full_scan(self):
        def nothing(video, folder, *args):
            folder.mkdir(exist_ok=True)
            for name in ("a.json","b.json"):
                (folder/name).write_text("[]")
            return ([],[])
        with patch.object(worker,"probe",return_value=650), \
             patch.object(worker,"read_part",side_effect=nothing), \
             patch.object(worker,"analyze") as analyze:
            worker.run_job(self.job)
            self.assertEqual(worker.read(self.job/"state.json")["state"],"inspect")
            analyze.assert_not_called()

    def test_corrupt_response_is_not_cached_or_given_to_other_side(self):
        p = self.job/"part-002"
        p.mkdir()
        (p/"a.json").write_text(json.dumps([rally(0)]))
        bad = [dict(rally(0), after=[0,0])]
        with patch.object(reader,"sheets",return_value=[]), \
             patch.object(reader,"read_images",side_effect=[bad,[rally(0)]]) as fetch:
            self.assertEqual(reader.read_part(self.video,p,0,20,90,""),[[rally(0)]]*2)
            self.assertEqual(fetch.call_count,2)
            self.assertEqual(worker.read(p/"b.json"),[rally(0)])
        reader.check_part([],0,20,90)
        reader.check_part([dict(rally(0),end=None,after=None)],0,20,90)
        for rows in ([rally(0),rally(2)], [dict(rally(0),end=None),rally(1)], [None]):
            with self.assertRaises(ValueError):
                reader.check_part(rows,0,30,90)

    def test_point_conflict_retries_blind_and_preserves_uncertain_touch(self):
        p = self.job/"part-002"
        p.mkdir()
        (p/"b.json").write_text(json.dumps([rally(0)]))
        event = dict(rally(0)["events"][0], action="block", result="point", status="check")
        bad = dict(rally(0), events=[event], note="rejected-guess")
        uncertain = dict(rally(0), scorer="unknown", review=True,
                         events=[dict(event, result=None, grade_status="check")])
        with patch.object(reader,"sheets",return_value=[]), \
             patch.object(reader,"read_images",side_effect=[[bad],[uncertain]]) as fetch:
            rows = reader.read_part(self.video,p,0,20,90,"")
        self.assertEqual(rows, [[uncertain], [rally(0)]])
        first, retry = [call.args[1] for call in fetch.call_args_list]
        self.assertEqual(retry, first + reader.RETRY_RULES)
        self.assertIn("block/point", retry)
        self.assertNotIn("rejected-guess", retry)
        self.assertEqual(worker.read(p/"a.json"), [uncertain])
        with patch.object(reader,"sheets",return_value=[]), \
             patch.object(reader,"read_images",return_value=[bad]):
            with self.assertRaisesRegex(ValueError, "personal point conflict"):
                reader.read_part(self.video,self.job/"part-003",0,20,90,"")
        self.assertFalse((self.job/"part-003"/"a.json").exists())

    def test_long_rally_expands_context_without_changing_original(self):
        p = self.parts[1]
        original = json.dumps([dict(rally(1),end=None,after=None)])
        (p/"a.json").write_text(original)
        with patch.object(reader,"read_part",return_value=([rally(1)],[])) as read:
            reader.recover(self.video, p, 100, "")
            self.assertGreater(read.call_args.kwargs["tail"], 22)
        self.assertEqual((p/"a.json").read_text(),original)
        rows, issues = worker.join(self.parts,"a",100)
        self.assertEqual(issues[0]["reason"],"tail")
        self.assertTrue(rows[-1]["review"])
        self.assertEqual(rows[-1]["after"], [2,0])
