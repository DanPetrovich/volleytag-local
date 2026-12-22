import copy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root), str(root/"vision")]
import night_server as server
import night_worker as worker
import export_paired_reel as reel
import paired_review as pr
import score_gaps as gaps


def play(i):
    return dict(set=1, start=10*i, end=10*i+6, before=[i,0], after=[i+1,0],
                scorer="team", events=[], note="Live")


def missing():
    event = dict(action="defense", time_s=11, note="Pass", status="likely", result="perfect")
    return dict(play(1), serve_visible=False, events=[event, dict(event, time_s=14)])


class ScoreGaps(unittest.TestCase):
    def setUp(self):
        self.plays = [play(0), play(2)]
        self.rows = pr.compare(self.plays, self.plays)
        self.gap, = gaps.windows(self.rows)

    def test_only_one_missing_point_with_two_clear_anchors(self):
        for other in (play(1), dict(play(2), set=2)):
            seq = [play(0), other]
            self.assertFalse(list(gaps.windows(pr.compare(seq,seq))))
        for other in (play(3), dict(play(2), start=100, end=104), dict(play(2),start=6)):
            seq = [play(0), other]
            gap, = gaps.windows(pr.compare(seq,seq))
            self.assertEqual(gap["status"],"ambiguous")
        changed = [play(0),dict(play(2),before=[1,1],after=[2,1])]
        gap, = gaps.windows(pr.compare(self.plays,changed))
        self.assertEqual(gap["status"],"disputed")
        with patch.object(gaps,"frames") as frames:
            self.assertEqual(gaps.inspect(None,gap,"",None,None),gap)
            frames.assert_not_called()

    def test_no_invented_play_or_serve(self):
        row = missing()
        for other in ([], [row,row], [None], [dict(row,before=[0,0])],
                      [dict(row, note="")], [dict(row, start=5)], [dict(row,end=21)],
                      [dict(row, start=14, end=18,events=[])],
                      [dict(row,events=[dict(row["events"][0],action="serve")])],
                      [dict(row,events=[dict(row["events"][0],time_s=9)])]):
            item = gaps.decide(self.gap, [[row],other])
            self.assertNotIn("row",item)
            rows = copy.deepcopy(self.rows)
            pr.apply_recovery(rows,{"r2":item})
            self.assertEqual(len(rows),2)
            self.assertIn("gap",rows[1]["flags"])
            self.assertEqual(rows[1]["score_gap"]["start"],6)

    def test_proposals_cannot_score_and_original_numbers_do_not_move(self):
        raw = missing()
        other = dict(raw, start=9, serve_visible=True)
        check = gaps.decide(self.gap,[[raw],[other]])
        pr.apply_recovery(self.rows,{"r2":check})
        self.assertEqual([r["id"] for r in self.rows],["r1","r1a","r2"])
        self.assertEqual(self.rows[-1]["flags"],[])
        new = self.rows[1]
        self.assertTrue(new["partial"])
        self.assertEqual(new["a"]["scorer"],"unknown")
        self.assertEqual(len(new["slots"]),2)
        for slot in new["slots"]:
            for k in ("a","b"):
                self.assertEqual(slot[k]["status"],"check")
                self.assertIsNone(slot[k]["result"])
        self.assertEqual(pr.summary(self.rows)["recovery"]["candidates"],1)
        self.rows[2]["slots"].append(dict(a=raw["events"][0],b=None))
        self.assertEqual([c["index"] for c in reel.chapters(self.rows)],["1a",2])
        self.assertEqual(pr.summary(self.rows)["gaps"]["rallies"],0)
        self.assertEqual(raw["events"][0]["status"],"likely")
        with self.assertRaises(ValueError):
            pr.apply_recovery(self.rows,{"r2":check})

    def test_cache_is_bound_to_inputs_and_one_read_can_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            with patch.object(gaps,"frames",return_value=[1]) as render, \
                 patch.object(gaps,"read_images",return_value=[missing()]) as model:
                def run(lock="frozen"):
                    return gaps.inspect(None,self.gap,"shirt",cache,lock)
                result = run()
                self.assertEqual(run(),result)
                render.assert_called_once()
                self.assertEqual(model.call_count,2)
                self.assertNotIn("[1,0]",model.call_args.args[1].replace(" ",""))
                (cache/"r2-b.json").unlink()
                self.assertEqual(run(),result)
                self.assertEqual(model.call_count,3)
                with self.assertRaises(ValueError):
                    run("different")
                self.assertEqual(model.call_count,3)

    def test_outside_marks_stay_in_event_denominators(self):
        log = [dict(time_s=t, set=1, action="attack",result="kill") for t in (15,18)]
        outside = pr.journal_slots(self.rows,log)
        result = pr.summary(self.rows,outside)
        self.assertEqual(result["unassigned"],2)
        self.assertEqual(result["agreement"]["a"]["marked"],2)
        self.assertEqual(result["agreement"]["b"]["marked_points"],2)
        self.assertEqual(result["journal"]["rallies"],0)

    def test_separate_review_for_ready_job_never_overwrites_decisions(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir,Path.cwd())
        os.chdir(temp.name)
        video = worker.ROOT/"demo"/"source.mp4"
        video.parent.mkdir(parents=True)
        video.write_bytes(b"demo")
        job = worker.enqueue(video,"Replay")
        worker.fetch(job,str(video))
        part = job/"part-000"
        part.mkdir()
        for side in "ab":
            worker.atomic(part/(side+".json"),self.plays)
        base = worker.assemble(job,[part],90)
        stats = worker.publish(base,"Original")
        worker.atomic(job/"state.json",dict(state="ready",summary=stats))
        worker.atomic(base/"answers.json",{"keep":True})
        originals = {p:pr.digest(p) for p in [*base.iterdir(),job/"state.json"]}
        with patch.object(gaps,"frames",return_value=[1]), \
             patch.object(gaps,"read_images",return_value=[dict(missing(),events=[])]) as model:
            report = worker.recover_finished(job.name)
            self.assertEqual(worker.recover_finished(job.name),report)
            self.assertEqual(model.call_count,2)
        self.assertEqual(report["recovery"]["rallies"],1)
        self.assertEqual(report["union"]["rallies"],0)
        self.assertEqual({p:pr.digest(p) for p in originals},originals)
        view = server.review_data(job/"recovered/index.html")
        self.assertEqual(view["rows"][1]["slots"][0]["id"],"r1a.1")
        self.assertTrue(server.PRIVATE.fullmatch(view["target"]))
        self.assertFalse(server.PRIVATE.fullmatch(str(job/"recovered/forecast.json")))
        self.assertFalse(Path(view["target"]).exists())
        self.assertIn("/recovered/index.html#gaps",server.dashboard())
        self.assertIn("/morning/index.html",server.dashboard())
        with self.assertRaises(ValueError):
            worker.recover_finished("../"+job.name)

    def test_reader_failure_preserves_baseline(self):
        with patch.object(gaps,"snapshot",return_value=({"rows":self.rows,"video":"test"},"lock")), \
             patch.object(gaps,"inspect",side_effect=RuntimeError):
            checks = gaps.review(None,"",None)
        self.assertEqual(checks["r2"]["status"],"failed")
        pr.apply_recovery(self.rows,checks)
        self.assertEqual(pr.summary(self.rows)["gaps"]["rallies"],1)
