"""Small token-bucket rate limiter for external tools."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from repoagent.errors import ExternalRateLimitError


@dataclass(slots=True)
class TokenBucketRateLimiter:
    capacity: int = 4
    refill_per_second: float = 2.0
    _tokens: float = field(init=False)
    _updated_at: float = field(init=False)

    def __post_init__(self) -> None:
        self._tokens = float(self.capacity)
        self._updated_at = time.monotonic()

    def acquire(self) -> None:
        now = time.monotonic()
        elapsed = now - self._updated_at
        self._updated_at = now
        self._tokens = min(float(self.capacity), self._tokens + elapsed * self.refill_per_second)
        if self._tokens < 1:
            raise ExternalRateLimitError("external tool rate limit exceeded")
        self._tokens -= 1
