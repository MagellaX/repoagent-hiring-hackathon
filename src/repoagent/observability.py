"""JSONL tracing for agent sessions."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class JsonlTracer:
    path: Path | None = None

    def emit(self, event: str, **payload: Any) -> None:
        record = {
            "ts": round(time.time(), 6),
            "event": event,
            **payload,
        }
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")
