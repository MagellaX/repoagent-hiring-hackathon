"""Retry policy with exponential backoff."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, TypeVar

from repoagent.errors import AgentError

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_seconds: float = 0.05
    max_delay_seconds: float = 0.5

    def run(self, fn: Callable[[], T]) -> tuple[T, int]:
        attempt = 1
        while True:
            try:
                return fn(), attempt
            except AgentError as exc:
                if not exc.retryable or attempt >= self.max_attempts:
                    raise
                delay = min(self.max_delay_seconds, self.base_delay_seconds * (2 ** (attempt - 1)))
                time.sleep(delay)
                attempt += 1
