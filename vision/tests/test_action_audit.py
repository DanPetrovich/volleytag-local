import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import action_audit as audit


def vote(t=10, action="attack", result="kill", status="likely", **kw):
    return dict(time_s=t, action=action, result=result, status=status, **kw)


def log(t=10, action="attack", result="kill", **kw):
    return dict(time_s=t+audit.LAG, set=1, action=action, result=result, **kw)


def row(left=(), right=(), n=1, **kw):
    def read(events):
        return dict(events=list(events), before=[n-1, 0], after=[n, 0])
    return dict(id=f"r{n}", set=1, start=30*n-25, end=30*n-12,
                a=read(left), b=read(right), **kw)


class TestActionAudit(unittest.TestCase):
    def test_blind_and_immutable(self):
        raw = [row([vote()], [vote(10.2, result="in_play")])]
        baseline = audit.predict(raw)
        raw[0].update(slots=[{"h": log(10)}], journal=[log(9)], answers={"r1": "b"})
        self.assertEqual(audit.predict(raw), baseline)
        before = copy.deepcopy(baseline)
        game = dict(rows=baseline, paired=True)
        checks = audit.evaluate(game, {"log": audit.attach(baseline, [log(result="in_play")])})
        self.assertEqual(checks["checks"]["log"]["draft"]["summary"]["exact"], 0)
        self.assertEqual(checks["checks"]["log"]["b"]["summary"]["exact"], 1)
        self.assertEqual(baseline, before)

    def test_reserve_and_grade_priority(self):
        rows = audit.predict([row([vote(status="check"), vote(15, result=None)],
                                  [vote(15.1, result="defended")])])
        self.assertEqual([p["result"] for p in audit.proposals(rows[0], "draft")], ["defended"])
        self.assertEqual(len(audit.proposals(rows[0], "all")), 2)
        self.assertEqual(len(audit.proposals(rows[0], "a")), 2)
        both = vote(status="check")
        paired = audit.predict([row([both], [both])])[0]
        self.assertTrue(audit.proposals(paired, "draft")[0]["review"])

    def test_supplement_never_overwrites(self):
        zoom = vote(10, "serve", None)
        rows = audit.predict([row(zoom=[zoom])])
        result, = audit.compare(rows, audit.attach(rows, [log(10, "serve", "ace")]))
        self.assertEqual(result["kind"], "unknown")
        self.assertIsNone(result["basic"])
        self.assertTrue(result["ai"]["review"])
        self.assertEqual(audit.proposals(rows[0], "a"), [])
        with self.assertRaises(ValueError):
            audit.predict([row([vote()], zoom=[zoom])])

    def test_order_and_clock_not_grade(self):
        rows = audit.predict([row([vote(9, result="covered"), vote(14)])])
        items = audit.compare(rows, audit.attach(rows, [log(9.1)]))
        self.assertEqual([x["kind"] for x in items], ["grade", "extra"])
        items = audit.compare(rows, audit.attach(rows, [log(14), log(9, result="in_play")]))
        self.assertEqual([x["kind"] for x in items], ["detail", "exact"])
        self.assertTrue(all(x["basic"] for x in items))
        self.assertEqual(audit.summarize(items)["exact"], 1)

    def test_late_entry_and_strict_clock(self):
        rows = audit.predict([row([vote()])])
        ref = audit.attach(rows, [log(26.5, rally="r1")])
        item, = audit.compare(rows, ref)
        self.assertTrue(item["sensitive"])
        self.assertEqual(audit.summarize(audit.compare(rows, ref, tolerance=2))["pairs"], 0)
        unlinked = audit.attach(rows, [log(26.5)])
        self.assertEqual(audit.summarize(audit.compare(rows, unlinked))["outside"], 1)
        with self.assertRaises(ValueError):
            audit.attach(rows, [dict(log(10, rally="r1"), set=2)])

    def test_point_total_is_not_rally_agreement(self):
        rows = audit.predict([row([vote()]), row(n=2)])
        stats = audit.summarize(audit.compare(rows, audit.attach(rows, [log(40)])))
        self.assertEqual(stats["manual_points"], stats["proposed_points"])
        self.assertEqual((stats["point_matches"], stats["missing"], stats["extra"]), (0, 1, 1))
        with self.assertRaises(ValueError):
            audit.summarize(audit.compare(rows, audit.attach(rows, [log(10), log(12)])))

    def test_partial_and_complete_miss(self):
        rows = audit.predict([row([vote(9)]), row([vote(40, status="check")], n=2)])
        ref = audit.attach(rows, [log(8, result="in_play"), log(12), log(40)])
        items = audit.compare(rows, ref)
        self.assertEqual([x["rally"] for x in items if x["gap"]], ["r2"])
        self.assertEqual(audit.summarize(items)["manual_rallies"], 2)
        self.assertEqual(audit.summarize(items)["shared_rallies"], 1)
        self.assertEqual(audit.summarize(audit.compare(rows, ref, "all"))["shared_rallies"], 2)

    def test_coarse_and_fine_agreement(self):
        rows = audit.predict([row([vote(6, "reception", "limited"), vote(10, result="blocked"),
                                  vote(14, "freeball", "positive")])])
        ref = audit.attach(rows, [log(6, "reception", "positive"), log(10, result="error"),
                                  log(14, "defense", "positive")])
        items = audit.compare(rows, ref)
        self.assertEqual([x["basic"] for x in items], [False, True, None])
        self.assertEqual([x["kind"] for x in items], ["grade", "grade", "type"])

    def test_invalid_inputs(self):
        for rows in ([row(), row()], [row([vote(-1)])], [row([vote(result="ace")])],
                     [row([vote(50)])], [row([vote(status="yes")])]):
            with self.assertRaises(ValueError):
                audit.predict(rows)
        with self.assertRaises(ValueError):
            audit.predict([row([], [vote()])], paired=False)

    def test_safe_report_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(audit, "local"):
            dest = Path(tmp)/"report"
            rows = audit.predict([row()])
            game = audit.evaluate(dict(title="</script><bad>", rows=rows, paired=True),
                                  {"log": audit.attach(rows, [])})
            page = audit.build([game], dest)
            self.assertFalse((dest/"points.html").exists())
            self.assertNotIn("</script><bad>", page.read_text(encoding="utf-8"))
            with self.assertRaises(FileExistsError):
                audit.build([], dest)


if __name__ == "__main__":
    unittest.main()
