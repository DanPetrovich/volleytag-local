#!/usr/bin/env python3
"""Download a private artifact from a short-lived signed URL with resume."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-size", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def log(report: Path, stage: str, **details: object) -> None:
    row = {
        "time": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        **details,
    }
    with report.with_suffix(".jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if os.name == "nt":
        if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
            raise RuntimeError("failed to inhibit Windows sleep")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.with_suffix(".jsonl").write_text("", encoding="utf-8")
    url = args.url_file.read_text(encoding="utf-8").strip()
    if not url.startswith("https://"):
        raise RuntimeError("signed URL is not HTTPS")
    log(args.report, "download_started", expected_size=args.expected_size)
    last_logged = -1
    for attempt in range(1, 21):
        current = args.output.stat().st_size if args.output.exists() else 0
        if current == args.expected_size:
            break
        headers = {"Range": f"bytes={current}-"} if current else {}
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                status = response.status
                mode = "ab" if current and status == 206 else "wb"
                if mode == "wb":
                    current = 0
                with args.output.open(mode) as handle:
                    while True:
                        chunk = response.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        current += len(chunk)
                        bucket = current // (256 * 1024 * 1024)
                        if bucket > last_logged:
                            last_logged = bucket
                            log(args.report, "download_progress", bytes=current,
                                expected_size=args.expected_size)
        except Exception as error:
            log(args.report, "download_retry", attempt=attempt,
                bytes=current, error=repr(error))
            time.sleep(10)
    actual_size = args.output.stat().st_size if args.output.exists() else 0
    if actual_size != args.expected_size:
        raise RuntimeError(
            f"download size mismatch: {actual_size} != {args.expected_size}")
    digest = sha256(args.output)
    payload = {
        "schema_version": 1,
        "kind": "volleytag.private-dataset-download",
        "bytes": actual_size,
        "sha256": digest,
        "complete": True,
    }
    args.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.url_file.unlink(missing_ok=True)
    log(args.report, "download_complete", bytes=actual_size, sha256=digest)


if __name__ == "__main__":
    main()
