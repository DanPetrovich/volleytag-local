#!/usr/bin/env python3
"""Loopback-only submission and review UI. No generic filesystem or private log access."""

from html import escape
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sys
import threading
from urllib.parse import parse_qs

from range_server import RangeRequestHandler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"vision"))
from night_worker import BASE_HINTS, QUEUE, enqueue, read, atomic
from paired_review import RESULTS
from participation import review_data

SERVICE_PORT = 18765
JOB = r"vision/runs/night-queue/\d{8}-\d{6}-[a-f0-9]{8}"
PRIVATE = re.compile(rf"{JOB}/(?:source\.mp4|(?:morning|recovered)/(?:index\.html|answers\.json|selection\.html|"
                     r"tracking\.html|touch\.html|selection\.json|highlights\.mp4|extended\.mp4))")
WRITES = threading.Lock()
LABELS = dict(wait="В очереди", source="Получаю запись", pilot="Проверяю фрагмент",
              review="Разбираю игру", gaps="Ищу пропущенные розыгрыши",
              focus="Проверяю крупные кадры", selection="Проверяю участие",
              export="Собираю нарезку", ready="Готово",
              inspect="Проба не пройдена. Нужна проверка записи и номера игрока.",
              error="Обработка остановлена")


def change_selection(relative, body):
    """Compare and swap one answer. A stale browser cannot replace another tab's work."""
    path = ROOT/relative
    if not PRIVATE.fullmatch(relative) or path.name != "selection.json" or path != path.resolve():
        raise ValueError("invalid selection path")
    data = review_data(path.with_name("selection.html"))
    key, value = body["id"], body["choice"]
    if (data["target"] != relative or body["lock"] != data["lock"]
            or key not in {r["id"] for r in data["rows"]}
            or value not in ("yes", "no", "unsure", None)
            or set(body) != {"lock", "id", "choice", "previous"}):
        raise ValueError("invalid selection")
    state = read(path) if path.exists() else dict(lock=data["lock"], answers={})
    answers = state["answers"]
    if state["lock"] != data["lock"] or answers.get(key) != body["previous"]:
        raise ValueError("stale selection")
    if value is None:
        answers.pop(key, None)
    else:
        answers[key] = value
    atomic(path, state)
    return read(path)


def validate_answers(data, body):
    if (body.get("kind") != "volleytag.paired-decisions" or body.get("schema_version") != 1
            or data["lock"] != body.get("lock") or not isinstance(body.get("answers"), dict)
            or set(body)-{"kind","schema_version","answers","lock","review_seconds"}
            or type(body.get("review_seconds", 0)) is not int or body.get("review_seconds", 0) < 0):
        raise ValueError("invalid review version")
    allowed = {}
    grades = {a+"/"+r for a,items in RESULTS.items() for r in items}
    for row in data["rows"]:
        allowed[row["id"]+".winner"] = {"player","team","opponent","error","unknown"}
        for s in row["slots"]:
            choices = {k for k in ("a","b","h") if (s.get(k) or {}).get("result")}
            allowed[s["id"]] = grades | choices | {"none","unsure"}
    if any(not isinstance(v,str) or v not in allowed.get(k,()) for k,v in body["answers"].items()):
        raise ValueError("invalid answer")


def dashboard():
    template = (ROOT/"web/night.html").read_text(encoding="utf-8")
    cards = []
    for path in sorted(QUEUE.glob("*/job.json"),reverse=True):
        job = path.parent
        config = read(path)
        name = escape(config["title"])
        state = read(job/"state.json") if (job/"state.json").exists() else {"state":"wait"}
        key = state["state"]
        text = LABELS[key]
        links = ""
        if key == "ready":
            extra = job/"recovered/summary.json"
            s = read(extra) if extra.is_file() else state["summary"]
            text = (f'{s["visible"]["rallies"]} розыгрышей · {s["union"]["rallies"]} с возможным участием'
                    f' · {s["contacts"]["rallies"]} для проверки касаний')
            folder = job/("recovered" if extra.is_file() else "morning")
            base = "/"+folder.as_posix()+"/"
            if (folder/"selection.html").is_file():
                report = review_data(folder/"selection.html")["report"]
                count = int(report["review"]["rallies"])
                links = f'<a href="{base}selection.html">Проверить участие · {count}</a>'
                text += f' · для проверки участия {count}'
            elif s.get("selection_error"):
                text += " · доступна полная проверка, отбор не завершён"
            links += f'<a href="{base}index.html#priority">Открыть разбор</a>'
            touch = job/"recovered"/"touch.html"
            if not touch.is_file():
                touch = folder/"touch.html"
            if touch.is_file():
                report = review_data(touch)["report"]
                count = int(report["review"]["rallies"])
                links += f'<a href="/{touch.as_posix()}">Только касание · проверить {count}</a>'
            elif (job/"touch-error.json").is_file():
                text += " · проверка касаний недоступна, основной разбор сохранён"
            elif config.get("touch") and "selection" in s:
                text += " · ожидается проверка касаний"
            tracked = job/"recovered"/"tracking.html"
            if not tracked.is_file():
                tracked = folder/"tracking.html"
            if tracked.is_file():
                links += f'<a href="/{tracked.as_posix()}">Сравнить с трекером №51 и №57</a>'
            elif (job/"tracking-error.json").is_file():
                text += " · трекер недоступен, исходный разбор сохранён"
            elif config.get("tracking") and "selection" in s:
                text += " · ожидается сравнение с трекером"
            if s.get("focus_error"):
                text += " · дополнительный просмотр не завершён"
            if "replay" in s:
                found = int(s["replay"]["found"])
                text += f' · ещё {found} после повтора'
                if found:
                    links += f'<a href="{base}index.html#zoom">Новые моменты · {found}</a>'
            if "recovery" in s:
                n = int(s["recovery"]["rallies"])
                left = int(s["gaps"]["rallies"])
                text += f' · восстановлено {n} · осталось скачков счёта {left}'
                links += f'<a href="{base}index.html#gaps">Скачки счёта · {n+left}</a>'
            if extra.is_file():
                links += f'<a href="/{job.as_posix()}/morning/index.html">Первый разбор и его решения</a>'
            if (folder/"extended.mp4").exists():
                links += f'<a href="{base}extended.mp4">Расширенный MP4</a>'
            if (folder/"highlights.mp4").exists():
                links += f'<a href="{base}highlights.mp4">Исходная нарезка</a>'
        elif key in ("review","pilot"):
            done = len(list(job.glob("part-*/[ab].json")))
            text += f' · {done} из {2*int(state["count"])} просмотров'
        elif key == "error":
            text += " · " + LABELS.get(state.get("step"),"") + " · " + escape(state.get("error",""))
        cards.append(f'<article><b>{name}</b><p>{text}</p>{links}</article>')
    empty = "<p>Здесь появятся твои матчи и ссылки на разбор.</p>"
    return template.replace("__HINTS__", escape(BASE_HINTS)).replace("__GAMES__", "".join(cards) or empty)


class Handler(RangeRequestHandler):
    def trusted(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}",f"localhost:{port}"}

    def do_GET(self):
        if not self.trusted():
            self.send_error(403)
            return
        if self.path == "/":
            data = dashboard().encode()
            self.send_response(200)
            self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        # Dispatch only to the allowlisted file handler, never the main app's routes.
        with_file = self.send_head()
        if with_file:
            with with_file:
                self.copyfile(with_file, self.wfile)

    def send_head(self):
        rel = self.path[1:]
        path = ROOT/rel
        if (not self.trusted() or not PRIVATE.fullmatch(rel)
                or path != path.resolve() or not path.is_file()):
            self.send_error(404)
            return None
        return super().send_head()

    def do_POST(self):
        if not self.trusted() or self.headers.get("Origin") != "http://"+self.headers["Host"]:
            self.send_error(403)
            return
        try:
            n = int(self.headers["Content-Length"])
            if not 0 < n <= 131072:
                raise ValueError("invalid size")
            raw = self.rfile.read(n).decode()
            if self.path == "/queue":
                fields = parse_qs(raw,max_num_fields=7)
                with WRITES:
                    enqueue(fields["url"][0], fields["title"][0], fields["hints"][0],
                            fields.get("focus") == ["yes"], orange=fields.get("orange") == ["yes"],
                            tracking=fields.get("tracking") == ["yes"], touch=fields.get("touch") == ["yes"])
                self.send_response(303)
                self.send_header("Location","/")
                self.end_headers()
                return
            if self.path == "/api/selection":
                body = json.loads(raw)
                with WRITES:
                    state = change_selection(body.pop("target"), body)
                self.send_json(200, state)
                return
            if self.path != "/api/save-dataset-audit":
                raise ValueError("unknown route")
            body = json.loads(raw)
            rel = body.pop("auditPath")
            path = ROOT/rel
            if not PRIVATE.fullmatch(rel) or path.name != "answers.json" or path != path.resolve():
                raise ValueError("invalid review path")
            with WRITES:
                data = review_data(path.with_name("index.html"))
                if data["target"] != rel:
                    raise ValueError("wrong target")
                validate_answers(data,body)
                if path.exists() and read(path)["lock"] != body["lock"]:
                    raise ValueError("stale decisions")
                atomic(path,body)
            self.send_json(200, {"ok":True,"path":rel})
        except (ValueError,TypeError,KeyError,OSError,IndexError,AttributeError):
            self.send_json(400, {"ok":False,"error":"Проверь ссылку, название и версию разбора."})


if __name__ == "__main__":
    os.umask(0o077)
    os.chdir(ROOT)
    ThreadingHTTPServer(("127.0.0.1", SERVICE_PORT), Handler).serve_forever()
