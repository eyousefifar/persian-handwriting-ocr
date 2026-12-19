"""A run log: timestamped lines on stdout and, when a path is given, appended to that file as well."""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path


class RunLog:
    def __init__(self, path: Path | None = None):
        self.start = time.monotonic()
        self.file = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.file = path.open("a", encoding="utf-8")

    def __call__(self, message: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} [{time.monotonic() - self.start:8.1f}s] {message}"
        print(line, file=sys.stdout, flush=True)
        if self.file:
            self.file.write(line + "\n")
            self.file.flush()
