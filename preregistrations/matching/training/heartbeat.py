"""Heartbeat logger: writes a status line every N seconds during long runs.

Pattern: a stage instantiates `Heartbeat(name, log_path, interval_sec=900)`
and calls `tick(state_dict)` whenever it makes progress. The Heartbeat
records the latest state; a background thread flushes it to `log_path`
every `interval_sec` seconds plus once at start and once on shutdown.
This keeps log volume bounded for runs that may take hours.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Heartbeat:
    def __init__(self, name: str, log_path: Path, interval_sec: int = 900) -> None:
        self.name = name
        self.log_path = Path(log_path)
        self.interval_sec = interval_sec
        self._state: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def start(self) -> None:
        self._write({"event": "start", "name": self.name})
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self, final_state: Optional[dict] = None) -> None:
        if final_state:
            self.tick(final_state)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._write({"event": "stop", "name": self.name, "state": self._snapshot()})

    def tick(self, state: dict[str, Any]) -> None:
        with self._lock:
            self._state.update(state)

    def _snapshot(self) -> dict:
        with self._lock:
            return dict(self._state)

    def _loop(self) -> None:
        # First heartbeat after one interval; further every interval.
        while not self._stop.wait(self.interval_sec):
            self._write({"event": "heartbeat", "name": self.name, "state": self._snapshot()})

    def _write(self, payload: dict) -> None:
        payload = {"ts": _ts(), **payload}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")


def log_event(log_path: Path, event: str, **fields: Any) -> None:
    """One-off log line (for outside Heartbeat context)."""
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"ts": _ts(), "event": event, **fields}
    with Path(log_path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload) + "\n")
