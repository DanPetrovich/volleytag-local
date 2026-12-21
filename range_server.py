#!/usr/bin/env python3
"""Small local HTTP server with byte-range support for large video files."""

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import re
import sys
import urllib.error
import urllib.request
import uuid


VOICE_SYSTEM_PROMPT = """Ты преобразуешь короткую русскую голосовую команду разметки волейбола в JSON.
Верни только объект с полями action, result, detail, rallyOutcome, confidence.
Определи одно действие самого игрока. Если действие или оценка неясны, укажи null для соответствующего поля.
Коды action и допустимые result
- reception — приём подачи, в том числе короткая команда «приём».
- freeball — принял свободный мяч от соперника, фрибол или переходящий мяч без атаки.
Для reception и freeball выбирай perfect (идеальный, все варианты), positive (позитивный, несколько вариантов в пределах трёх метров), limited (несколько вариантов из-за трёх метров), negative (один вынужденный вариант), overpass (после приёма сразу за сетку или остаётся только перекинуть), error (потеряли очко).
- attack — попытка забить, включая свою скидку или накат. kill (очко), positive (сорвал контратаку), covered (свои подняли отскок от блока), defended (соперник может атаковать), in_play (игра продолжается без уточнения), blocked (очко блоком соперника), error (ошибка).
- serve — подача. ace, out_of_system (выбитый приём), in_play, error.
- block — свой блок. point, touch, blockout.
- defense — защита после чужой атаки, включая скидку и накат. perfect (довёл до связки), positive (под атаку), in_play (просто поднял), overpass (сразу за сетку), error (не поднял).
- set — передача партнёру под удар. perfect (удобная против нуля или одного на блоке), positive (удобная против двух или трёх), negative (неудобная), overpass (перешла за сетку), error (потеря очка).
- free_return — просто перекинул сопернику без попытки забить. in_play или error. Если сама перекидка сразу принесла очко, выбери attack/kill. При отдельной ошибке соперника очко игроку не даётся.
- cover — страховал отскок от блока после своей или командной атаки. perfect (под атаку), in_play (поднял), error (не поднял).
- save — спасение для партнёра после его сложного касания. in_play или error.
detail равно blockout только когда атакующий попал от блока соперника в аут, иначе null.
rallyOutcome равно won, lost или null. Очко атакой, эйс и блок-очко означают won. Ошибка с потерей очка и результативный блок соперника означают lost. Если розыгрыш продолжился и итог не назван, укажи null.
Примеры action/result. «Атака блокаут» даёт attack/kill с detail=blockout. «Мою скидку подняли» даёт attack/in_play. «Подачу принял позитивно» даёт reception/positive. «Перекинул через сетку, в игре» даёт free_return/in_play."""


class RangeRequestHandler(SimpleHTTPRequestHandler):
    range_to_send = None

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/":
            self.send_response(302)
            self.send_header("Location", "/web/index.html")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        # config.local.js is intentionally ignored so secrets never enter Git.
        # A fresh clone should still load without a noisy, misleading 404.
        if self.path.split("?", 1)[0] == "/config.local.js":
            config_path = Path(__file__).resolve().parent / "config.local.js"
            if not config_path.exists():
                body = b"window.VOLLEYTAG_CONFIG ||= {};\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
        super().do_GET()

    def do_POST(self):
        if self.path == "/api/save-dataset-audit":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                audit_path = str(payload.pop("auditPath", ""))
                root = Path(__file__).resolve().parent
                destination = (root / audit_path).resolve()
                if root not in destination.parents or destination.suffix != ".json":
                    raise ValueError("Недопустимый путь аудита")
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                self.send_json(200, {"ok": True, "path": str(destination.relative_to(root))})
            except Exception as error:
                self.send_json(400, {"ok": False, "error": str(error)})
            return
        if self.path == "/api/save-training-data":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                video_path = str(payload.get("video", ""))
                root = Path(__file__).resolve().parent
                destination = (root / video_path).resolve().parent / "player-51-training-data.json"
                if root not in destination.parents:
                    raise ValueError("Недопустимый путь видео")
                destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                self.send_json(200, {"ok": True, "path": str(destination.relative_to(root))})
            except Exception as error:
                self.send_json(400, {"ok": False, "error": str(error)})
            return
        if self.path not in ("/api/parse-voice", "/api/transcribe-voice"):
            self.send_error(404)
            return
        transcript = ""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            if self.path == "/api/transcribe-voice":
                if not raw_body:
                    raise ValueError("Пустая аудиозапись")
                transcript = self.transcribe_with_groq(raw_body, self.headers.get("Content-Type", "audio/webm"))
            else:
                payload = json.loads(raw_body or b"{}")
                transcript = str(payload.get("text", "")).strip()
            if not transcript:
                raise ValueError("Пустая команда")
            result = self.parse_voice_with_groq(transcript)
            result = self.normalize_voice_event(transcript, result)
            self.write_voice_log({"status": "ok", "transcript": transcript, "event": result})
            self.send_json(200, {"ok": True, "transcript": transcript, "event": result})
        except FileNotFoundError:
            self.send_json(503, {"ok": False, "error": "Добавь ключ Groq в файл .groq-key"})
        except Exception as error:
            self.write_voice_log({"status": "error", "transcript": transcript, "error": str(error)})
            self.send_json(400, {"ok": False, "error": str(error)})

    def write_voice_log(self, record):
        record = {"timestamp": datetime.now(timezone.utc).isoformat(), **record}
        path = Path(__file__).resolve().parent / "volleytag-voice.log"
        with path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")

    def normalize_voice_event(self, transcript, event):
        # A tip or a free ball may be incoming or outgoing. Never rewrite the
        # player's role just because the transcript mentions another contact.
        if event.get("action") != "defense":
            return event
        text = transcript.lower().replace("ё", "е")
        if re.search(r"\bне (поднял|достал)а?\b", text):
            event["result"] = "error"
            event["rallyOutcome"] = "lost"
        return event

    def send_json(self, status, value):
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def parse_voice_with_groq(self, transcript):
        key_path = Path(__file__).resolve().parent / ".groq-key"
        api_key = os.environ.get("GROQ_API_KEY") or key_path.read_text(encoding="utf-8").strip()
        request_body = json.dumps({
            "model": "openai/gpt-oss-20b",
            "temperature": 0,
            "max_completion_tokens": 1200,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": VOICE_SYSTEM_PROMPT},
                {"role": "user", "content": transcript},
            ],
        }).encode("utf-8")
        request = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=request_body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "VolleyTag-Local/2.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Groq ответил {error.code}: {detail[:300]}") from error
        return json.loads(data["choices"][0]["message"]["content"])

    def transcribe_with_groq(self, audio, mime_type):
        key_path = Path(__file__).resolve().parent / ".groq-key"
        api_key = os.environ.get("GROQ_API_KEY") or key_path.read_text(encoding="utf-8").strip()
        boundary = f"----VolleyTag{uuid.uuid4().hex}"
        extension = "mp4" if "mp4" in mime_type else "wav" if "wav" in mime_type else "webm"
        parts = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-large-v3-turbo\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nru\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"voice.{extension}\"\r\nContent-Type: {mime_type}\r\n\r\n".encode(),
            audio,
            f"\r\n--{boundary}--\r\n".encode(),
        ]
        request = urllib.request.Request(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            data=b"".join(parts),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "User-Agent": "VolleyTag-Local/2.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Groq Speech-to-Text ответил {error.code}: {detail[:300]}") from error
        return str(data.get("text", "")).strip()

    def send_head(self):
        range_header = self.headers.get("Range")
        if not range_header:
            self.range_to_send = None
            return super().send_head()

        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.range_to_send = None
            return super().send_head()

        match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
        if not match:
            self.send_error(416, "Invalid byte range")
            return None

        file_size = path.stat().st_size
        start_text, end_text = match.groups()
        if start_text:
            start = int(start_text)
            end = int(end_text) if end_text else file_size - 1
        else:
            suffix_length = int(end_text or 0)
            start = max(0, file_size - suffix_length)
            end = file_size - 1

        if start >= file_size or start > end:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{file_size}")
            self.end_headers()
            return None

        end = min(end, file_size - 1)
        file = path.open("rb")
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Last-Modified", self.date_time_string(path.stat().st_mtime))
        self.end_headers()
        file.seek(start)
        self.range_to_send = end - start + 1
        return file

    def copyfile(self, source, outputfile):
        if self.range_to_send is None:
            return super().copyfile(source, outputfile)

        remaining = self.range_to_send
        try:
            while remaining > 0:
                chunk = source.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                outputfile.write(chunk)
                remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            # The browser cancels an older range request when the user seeks again.
            pass


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    os.chdir(Path(__file__).resolve().parent)
    server = ThreadingHTTPServer(("127.0.0.1", port), RangeRequestHandler)
    print(f"VolleyTag открыт: http://127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
