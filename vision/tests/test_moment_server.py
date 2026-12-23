from http.client import HTTPConnection
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from moment_server import Review, make_server


class MomentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source.mp4"
        self.source.write_bytes(b"012345")
        (self.root / "uncertain.mp4").write_bytes(b"abcdef")
        self.rows = [
            dict(key="a", s=2, n=7, start=1, pause=3, t=11, f=11),
            dict(key="b", s=2, n=7, start=5, pause=7, t=11.45, f=11.44),
        ]
        self.index = self.root / "uncertain-index.json"
        self.index.write_text(json.dumps(self.rows))
        self.review = Review(self.root, self.source)

    def payload(self, key, value, revision=0):
        return dict(batch=self.review.batch, revision=revision, key=key, choice=value)

    def test_same_rally_independent_answers_correction_and_restart(self):
        previous = self.root / "answers.json"
        previous.write_text("unchanged")
        self.review.change(self.payload("a", "no"))
        self.review.change(self.payload("b", "yes", 1))
        saved = Review(self.root, self.source)
        self.assertEqual(saved.state["answers"], {"a": "no", "b": "yes"})
        saved.change(self.payload("a", "unclear", 2))
        saved.change(self.payload("b", None, 3))
        self.assertEqual(Review(self.root, self.source).state["answers"], {"a": "unclear"})
        self.assertEqual(previous.read_text(), "unchanged")
        self.assertEqual(json.loads(self.index.read_text()), self.rows)

    def test_invalid_key_or_answer_not_saved(self):
        for key, value in [("7", "yes"), ("a", "maybe"), ("b", 1), ([], "no")]:
            with self.assertRaises(ValueError):
                self.review.change(self.payload(key, value))
        self.assertFalse(self.review.path.exists())

    def test_duplicate_keys_and_changed_index_rejected(self):
        self.review.change(self.payload("a", "no"))
        self.rows[0]["t"] += 0.1
        self.index.write_text(json.dumps(self.rows))
        with self.assertRaisesRegex(ValueError, "match"):
            Review(self.root, self.source)
        self.rows[1]["key"] = "a"
        self.index.write_text(json.dumps(self.rows))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            Review(self.root, self.source)

    def test_failed_replace_does_not_acknowledge_or_lose_previous_answer(self):
        before = self.review.change(self.payload("a", "yes"))
        with patch("moment_server.os.replace", side_effect=OSError):
            with self.assertRaises(OSError):
                self.review.change(self.payload("a", "no", 1))
        self.assertEqual(self.review.state, before)
        self.assertEqual(Review(self.root, self.source).state, before)

    def test_loopback_allowlist_range_and_stale_tabs(self):
        with make_server(self.root, self.source, 0) as server:
            threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
            host = f"127.0.0.1:{server.server_port}"

            def request(path, method="GET", body=None, **headers):
                client = HTTPConnection(host, timeout=3)
                try:
                    client.request(method, path, body=body, headers=headers)
                    response = client.getresponse()
                    return response.status, response.read()
                finally:
                    client.close()

            def save(origin):
                return request("/api/moments", "POST", json.dumps(self.payload("a", "no")),
                               Origin=origin, **{"Content-Type": "application/json"})[0]

            try:
                self.assertEqual(request("/")[0], 200)
                self.assertEqual(request("/source.mp4", Range="bytes=2-4"), (206, b"234"))
                self.assertEqual(request("/reel.mp4", Range="bytes=-2"), (206, b"ef"))
                self.assertEqual(request("/api/moments", Host="example.invalid")[0], 404)
                self.assertEqual(save("http://example.invalid"), 403)
                self.assertEqual(save("http://" + host), 200)
                self.assertEqual(save("http://" + host), 409)
                self.assertEqual(json.loads(request("/api/moments")[1])["answers"], {"a": "no"})
                for method in ("GET", "HEAD"):
                    for path in ("/moment-answers.json", "/../source.mp4", "/api/save-training-data"):
                        self.assertEqual(request(path, method)[0], 404)
            finally:
                server.shutdown()
