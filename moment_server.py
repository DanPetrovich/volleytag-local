"""Loopback-only review of individual touch proposals from an indexed reel."""

import argparse
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import tempfile
import threading

from range_server import RangeRequestHandler


WEB = Path(__file__).resolve().parent / "web"
CHOICES = ("no", "yes", "unclear")


class Conflict(Exception):
    pass


class Review:
    def __init__(self, directory, source):
        index = (directory / "uncertain-index.json").read_bytes()
        self.reel = directory / "uncertain.mp4"
        self.source = source
        if not self.reel.is_file() or not self.source.is_file():
            raise ValueError("Both the indexed reel and original video are required")
        self.batch = hashlib.sha256(index).hexdigest()
        self.path = directory / "moment-answers.json"
        self.lock = threading.Lock()
        self.items = []
        self.keys = set()
        for row in json.loads(index):
            key = row["key"]
            if (not isinstance(key, str) or not key or key in self.keys
                    or any(type(row[k]) is not int or row[k] < 1 for k in ("s", "n"))
                    or any(type(row[k]) not in (int, float) or not math.isfinite(row[k])
                           or row[k] < 0 for k in ("start", "pause", "f", "t"))
                    or row["start"] >= row["pause"]
                    or (self.items and self.items[-1]["pause"] >= row["start"])):
                raise ValueError("Invalid moment or duplicate key")
            self.keys.add(key)
            self.items.append({k: row[k] for k in ("key", "n", "s", "start", "pause", "f", "t")})
        if not self.items:
            raise ValueError("Empty moment index")
        self.state = {"batch": self.batch, "revision": 0, "answers": {}}
        if self.path.exists():
            saved = json.loads(self.path.read_bytes())
            if (saved["batch"] != self.batch or type(saved["revision"]) is not int
                    or any(k not in self.keys or v not in CHOICES for k, v in saved["answers"].items())):
                raise ValueError("Saved review does not match this index")
            self.state = saved

    def change(self, request):
        if not isinstance(request, dict) or set(request) != {"batch", "revision", "key", "choice"}:
            raise ValueError
        key, value = request["key"], request["choice"]
        if (not isinstance(key, str) or key not in self.keys or type(request["revision"]) is not int
                or (value is not None and value not in CHOICES)):
            raise ValueError
        with self.lock:
            if request["batch"] != self.batch or request["revision"] != self.state["revision"]:
                raise Conflict
            answers = self.state["answers"].copy()
            if value is None:
                answers.pop(key, None)
            else:
                answers[key] = value
            state = dict(self.state, answers=answers, revision=self.state["revision"] + 1)
            tmp = tempfile.NamedTemporaryFile(dir=self.path.parent, mode="w", delete=False)
            try:
                with tmp:
                    json.dump(state, tmp, indent=2)
                    tmp.write("\n")
                    tmp.flush()
                    os.fsync(tmp.fileno())
                os.replace(tmp.name, self.path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
            self.state = state
            return state


class Handler(RangeRequestHandler):
    def trusted(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        super().end_headers()

    def translate_path(self, path):
        return str(self.server.files[path.partition("?")[0]])

    def send_head(self):
        path = self.path.partition("?")[0]
        if not self.trusted() or path not in self.server.files or not self.server.files[path].is_file():
            self.send_error(404)
            return None
        return super().send_head()

    def do_GET(self):
        if self.trusted() and self.path == "/api/moments":
            review = self.server.review
            self.send_json(200, dict(review.state, items=review.items))
        else:
            # Use only the static allowlist, never dispatch to the general app's API.
            SimpleHTTPRequestHandler.do_GET(self)

    def do_POST(self):
        if not self.trusted() or self.headers.get("Origin") != "http://" + self.headers["Host"]:
            self.send_error(403)
            return
        if self.path != "/api/moments" or self.headers.get_content_type() != "application/json":
            self.send_error(400)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1024:
                raise ValueError
            result = self.server.review.change(json.loads(self.rfile.read(size)))
        except Conflict:
            self.send_error(409)
        except (ValueError, RecursionError):
            self.send_error(400)
        except OSError:
            self.send_error(500)
        else:
            self.send_json(200, result)


def make_server(directory, source, port):
    review = Review(directory, source)
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.review = review
    server.files = {
        "/": WEB / "moment-review.html",
        "/moment-review.css": WEB / "moment-review.css",
        "/moment-review.js": WEB / "moment-review.js",
        "/reel.mp4": review.reel,
        "/source.mp4": review.source,
    }
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Contains uncertain.mp4 and uncertain-index.json")
    parser.add_argument("source", type=Path, help="Original 25 fps match video")
    parser.add_argument("--port", type=int, default=18766)
    args = parser.parse_args()
    with make_server(args.directory.resolve(), args.source.resolve(), args.port) as httpd:
        print(f"http://127.0.0.1:{httpd.server_port}/", flush=True)
        httpd.serve_forever()
