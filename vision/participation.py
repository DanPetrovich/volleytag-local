"""Route the question 'did the player touch the ball?' without grading any action."""

import hashlib
from itertools import combinations
import json
from urllib.parse import quote

from paired_review import WEB, encode, local, save_once, snapshot


def evidence(row):
    # Journal slots, answers and the score of an action are deliberately absent.
    views = [(row[key] or {}).get("events", []) for key in ("a", "b")]
    views.append([s["zoom"] for s in row["slots"] if s.get("zoom")])
    return views


def corroborated(views):
    return any(x["action"] == y["action"] != "other"
               and abs(x["time_s"] - y["time_s"]) <= 2
               and "likely" in (x["status"], y["status"])
               for first, second in combinations(views, 2)
               for x in first for y in second)


def route(row, extra=None):
    """Monotonic safeguard: a proposed contact can never become an exclusion."""
    if row.get("partial") or set(row["flags"]).intersection({"gap", "boundary"}):
        return "review", "boundary"
    views = evidence(row)
    if not any(views):
        if "check" in row["flags"] or "contact" in row["flags"]:
            if not row.get("replay", "").strip():
                return "review", "empty"
            return "skip", "replay"
        return "skip", "clear"
    if corroborated(views):
        return "keep", "paired"
    if extra and corroborated(views + [extra["events"]]):
        return "keep", "verified"
    return "review", "uncertain"


def summarize(rows, checks=None):
    checks = checks or {}
    result = {}
    report = {}
    for row in rows:
        key = row["id"]
        decision, reason = route(row, checks.get(key))
        if decision == "skip" and any(evidence(row)):
            raise ValueError("lost a candidate")
        result[key] = dict(decision=decision, reason=reason)
        if key in checks:
            result[key]["extra"] = checks[key]
    for decision in ("keep", "review", "skip"):
        part = [r for r in rows if result[r["id"]]["decision"] == decision]
        report[decision] = dict(rallies=len(part),
                                seconds=round(sum(r["end"]-r["start"] for r in part), 2))
    report["checked"] = len(checks)
    report["verified"] = sum(x["reason"] == "verified" for x in result.values())
    return result, report


def audit(rows, plan, marked):
    """Use a separate, complete set of rally IDs only after freezing a plan."""
    ids = {r["id"] for r in rows}
    if not marked or len(ids) != len(rows) or plan.keys() != ids:
        raise ValueError("expected one decision per rally and a nonempty reference")
    candidates = {r["id"] for r in rows if any(evidence(r))}
    keep = {key for key, p in plan.items() if p["decision"] == "keep"}
    review = {key for key, p in plan.items() if p["decision"] == "review"}
    missed = marked - keep - review
    if candidates - keep - review or keep - candidates:
        raise ValueError("changed candidate pool")
    hits = len(marked & keep)
    baseline = len(candidates & marked)
    # Comparing integer products avoids rounding a regression away.
    guard = bool(keep) and hits * len(candidates) >= baseline * len(keep)
    return dict(total=len(ids), marked=len(marked), candidates=len(candidates),
                candidate_hits=baseline, kept=len(keep), kept_hits=hits,
                false_keeps=sorted(keep-marked), review=len(review),
                review_hits=len(marked & review), missed=sorted(missed),
                outside=sorted(marked-ids), precision_ok=guard,
                budget_ok=5*len(review) <= len(ids), safe=guard and not missed)


def review_data(path):
    html = path.read_text(encoding="utf-8")
    return json.loads(html.split('id="data" type="application/json">', 1)[1].split("</script>", 1)[0])


def project(row, decision):
    """Expose just the game clock and the video evidence. No log or grades."""
    src = row["a"] or row["b"]
    item = {key:row[key] for key in ("id", "set", "start", "end")}
    views = evidence(row)
    notes = [(row[key] or {}).get("note", "") for key in ("a", "b")]
    notes.append(row.get("replay", ""))
    if decision.get("extra"):
        views.append(decision["extra"]["events"])
        notes.append(decision["extra"]["note"])
    readings = []
    for name, note, events in zip(("ИИ 1", "ИИ 2", "Повтор", "Доп. просмотр"), notes, views):
        if note or events:
            readings.append(dict(name=name, note=note, times=[e["time_s"] for e in events]))
    return dict(item, before=src["before"], after=src["after"],
                decision=decision["decision"], reason=decision["reason"],
                gap=row.get("score_gap"), partial=row.get("partial",False), readings=readings)


def render(folder, hints, cache, verify=False, cached_only=False):
    """Keep earlier reviews and their answer files immutable."""
    import night_focus

    target = local(folder/"selection.json", ".json")
    page = folder/"selection.html"
    if page.exists():
        return review_data(page)["report"]
    if (folder/"selection.json").exists():
        raise FileExistsError("existing selection")
    data, lock = snapshot(folder)
    source = review_data(folder/"index.html")
    rows = source["rows"]
    expected = hashlib.sha256(encode([lock, rows, source["outside"]]).encode()).hexdigest()
    if source["lock"] != expected or source["video"] != "/" + quote(data["video"]):
        raise ValueError("wrong source review")
    checks = {}
    if verify:
        checks = night_focus.verify(data["video"], lock, rows, hints, cache, cached_only=cached_only)
    decisions, report = summarize(rows, checks)
    items = [project(r, decisions[r["id"]]) for r in rows]
    version = hashlib.sha256(encode([lock, items]).encode()).hexdigest()
    view = dict(title=source["title"], video=source["video"], target=target,
                lock=version, rows=items, report=report)
    html = (WEB/"selection.html").read_text(encoding="utf-8")
    code = (WEB/"selection.js").read_text(encoding="utf-8")
    html = html.replace('<script src="selection.js"></script>', "<script>\n"+code+"\n</script>")
    save_once(page, html.replace("__SELECTION__", encode(view)))
    return report
