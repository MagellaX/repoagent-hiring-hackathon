import pytest

from repoagent.errors import ExternalRateLimitError, RetryableToolError
from repoagent.rate_limit import TokenBucketRateLimiter
from repoagent.retry import RetryPolicy


def test_retry_policy_uses_retryable_errors():
    attempts = {"count": 0}

    def flaky():
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RetryableToolError("temporary")
        return "ok"

    value, attempt_count = RetryPolicy(max_attempts=3, base_delay_seconds=0).run(flaky)

    assert value == "ok"
    assert attempt_count == 3
    assert attempts["count"] == 3


def test_rate_limiter_rejects_when_bucket_empty():
    limiter = TokenBucketRateLimiter(capacity=1, refill_per_second=0)

    limiter.acquire()
    with pytest.raises(ExternalRateLimitError):
        limiter.acquire()
