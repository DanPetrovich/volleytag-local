import os
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root), str(root/"vision")]
import night_server as server
import night_worker as worker
import night_focus
import night_touch
import paired_review as pr
import participation as part


def event(t, status="likely", action="attack"):
    return dict(time_s=t, status=status, action=action, result=None, grade_status="check", note="Video")


def play(*events):
    return dict(set=1, start=0, end=10, events=list(events), before=[0,0], after=[1,0],
                note="Camera", scorer="unknown")


def pair(left=(), right=()):
    return pr.compare([play(*left)], [play(*right)])[0]


class Participation(unittest.TestCase):
    def test_require_corroboration_from_different_views(self):
        row = pair([event(2),event(3)])
        self.assertEqual(part.route(row)[0], "review")
        for extra in ([], [event(6)], [event(2,action="block")]):
            self.assertEqual(part.route(row, dict(events=extra))[0],"review")
        self.assertEqual(part.route(row, dict(events=[event(4)])),("keep","verified"))
        check = event(2, "check")
        self.assertEqual(part.route(pair([check],[check]))[0],"review")
        self.assertEqual(part.route(pair([event(2)],[check])),("keep","paired"))
        self.assertEqual(part.route(pair([event(2)],[event(4.01)]))[0],"review")
        row["journal"] = [event(2)]
        row["slots"][0]["h"] = event(2)
        self.assertEqual(part.route(row)[0],"review")

    def test_ambiguous_intervals_take_precedence(self):
        row = pair([event(2)],[event(2)])
        for k in ("gap", "boundary"):
            self.assertEqual(part.route(dict(row, flags=[k]))[0],"review")
        self.assertEqual(part.route(dict(row,partial=True))[0],"review")
        # A partial return to live play can hide a serve, even if both reads are empty.
        self.assertEqual(part.route(dict(pair(),partial=True))[0],"review")

    def test_no_silent_skip_of_unchecked_or_disputed_contacts(self):
        row = dict(pair(),flags=["check"])
        self.assertEqual(part.route(row)[0],"review")
        row["replay"] = ""
        self.assertEqual(part.route(row)[0],"review")
        row["replay"] = "Seen without a contact"
        self.assertEqual(part.route(row)[0],"skip")
        row["slots"].append(dict(zoom=event(6)))
        self.assertEqual(part.route(row)[0],"review")
        self.assertEqual(part.route(row,dict(events=[event(6)]))[0],"keep")
        for events in ([],[event(2)],[event(4,"check")]):
            for others in ([],[event(5)],[event(4,"check")]):
                if events or others:
                    self.assertNotEqual(part.route(pair(events,others))[0],"skip")

    def test_audit_guards_recall_and_precision_separately(self):
        rows = [pair([event(2)],[event(2)]),dict(pair([event(2)]),id="r2"),
                dict(pair(),id="r3")]
        plan, _ = part.summarize(rows)
        report = part.audit(rows,plan,{"r1","r2"})
        self.assertTrue(report["safe"])
        self.assertFalse(report["budget_ok"])
        self.assertEqual(report["kept_hits"],1)
        self.assertEqual(report["review_hits"],1)
        report = part.audit(rows,plan,{"r2"})
        self.assertFalse(report["precision_ok"])
        self.assertFalse(report["safe"])
        self.assertEqual(report["missed"],[])
        report = part.audit(rows,plan,{"r1","r3","lost"})
        self.assertEqual(report["missed"],["lost","r3"])
        self.assertFalse(report["safe"])
        plan["r2"]["decision"] = "skip"
        with self.assertRaises(ValueError):
            part.audit(rows,plan,{"r1"})

    def test_fresh_video_check_sees_no_previous_answers_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = pair([event(2,"check")])
            row["a"]["note"] = "OLD GUESS"
            row["journal"] = ["PRIVATE"]
            result = [dict(id="r1",events=[event(2)],note="Confirmed")]
            with patch.object(night_focus,"frames",return_value=[1]), \
                 patch.object(night_focus,"read_images",return_value=result) as reader:
                def run(lock="abc", cached=False):
                    return night_focus.verify("video",lock,[row],"shirt",Path(tmp),cached_only=cached)
                with self.assertRaises(ValueError):
                    run(cached=True)
                self.assertEqual(run(),run(cached=True))
                reader.assert_called_once()
                prompt = reader.call_args.args[1]
                for word in ("PRIVATE","OLD GUESS"):
                    self.assertNotIn(word,prompt)
                self.assertIn("1/4",prompt)
                with self.assertRaises(ValueError):
                    run("different")

    def test_page_and_single_decision_do_not_overwrite_old_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path.cwd()
            try:
                os.chdir(tmp)
                self.check_page()
            finally:
                os.chdir(cwd)

    def check_page(self):
        job = worker.QUEUE/"20260101-000000-aaaa0000"
        job.mkdir(parents=True)
        video = job/"source.mp4"
        video.write_bytes(b"test")
        for key in ("a","b"):
            worker.atomic(job/(key+".json"),[play(event(2,"check"))])
        folder = job/"morning"
        report = pr.freeze(video,[job/"a.json"],[job/"b.json"],folder)
        worker.atomic(job/"state.json",dict(state="ready",summary=report))
        worker.atomic(job/"job.json",dict(title="Example",hints="shirt"))
        pr.render(folder,"Game")
        worker.atomic(folder/"answers.json",{"untouched":True})
        old = {f:pr.digest(f) for f in folder.iterdir()}
        with patch.object(night_focus,"read_images") as model:
            report = worker.select_finished(job.name)
            self.assertEqual(report["review"]["rallies"],1)
            self.assertEqual(report,worker.select_finished(job.name))
            model.assert_not_called()
        page = folder/"selection.html"
        code = page.read_text().split("<script>",1)[1].split("</script>",1)[0]
        self.assertEqual(code.strip(),(pr.WEB/"selection.js").read_text().strip())
        subprocess.run(["node","--check"],input=code,text=True,check=True)
        data = server.review_data(page)
        self.assertIn("selection.html",server.dashboard())
        with patch.object(server,"ROOT",Path.cwd()):
            self.check_saving(data)
        originals = {f:pr.digest(f) for f in folder.iterdir()}
        yes = dict(id="r1", touch="yes", identity="number", time_s=3., evidence="contact", note="Visible")
        with patch.object(night_focus,"frames", return_value=[]), \
                patch.object(night_touch,"read_images", return_value=[yes]) as model:
            trial = night_touch.run(folder, "shirt")
            self.assertEqual(trial["confirmed"], ["r1"])
            self.assertEqual(trial, night_touch.run(folder, "shirt", cached_only=True))
            self.assertEqual(model.call_count, 2)
        self.assertIn("touch.html", server.dashboard())
        self.assertEqual(originals, {f:pr.digest(f) for f in originals})
        with patch.object(server,"ROOT",Path.cwd()):
            self.check_saving(server.review_data(folder/"touch.html"))
        self.assertEqual(old,{f:pr.digest(f) for f in old})
        self.assertFalse(server.PRIVATE.fullmatch(str(job/"participation-cache/r1.json")))
        with self.assertRaises(ValueError):
            worker.select_finished("../"+job.name)

    def check_saving(self,data):
        self.assertNotIn("journal",data["rows"][0])
        path = data["target"]
        body = dict(lock=data["lock"],id="r1",choice="unsure",previous=None)
        self.assertEqual(server.change_selection(path,body)["answers"],{"r1":"unsure"})
        for bad in ({},dict(id="r42"),dict(lock="other"),dict(choice="attack/kill"),dict(previous="no")):
            with self.assertRaises(ValueError):
                server.change_selection(path,{**body,**bad})
        with self.assertRaises(ValueError):
            server.change_selection(path.replace("selection.json","answers.json"),body)
        self.assertEqual(server.change_selection(path,dict(body,previous="unsure",choice=None))["answers"],{})
