"""Per-key RPM sliding-window rate limiter and per-team token & INR budget enforcer."""

import threading
import time
from collections import deque
from typing import Any, Optional


class RateLimitExceeded(Exception):
    def __init__(self, message: str, retry_after: int = 10, error_type: str = "rate_limit_exceeded"):
        super().__init__(message)
        self.message = message
        self.retry_after = retry_after
        self.error_type = error_type


class SlidingWindowRateLimiter:
    """Thread-safe per-key 60-second sliding window RPM limiter."""

    def __init__(self):
        self._windows: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check_and_consume(self, key_id: str, rpm_limit: int) -> None:
        if rpm_limit <= 0:
            raise RateLimitExceeded("API key RPM limit is 0", retry_after=60)
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._windows.setdefault(key_id, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= rpm_limit:
                retry_after = max(1, int(60.0 - (now - q[0])) + 1)
                raise RateLimitExceeded(
                    f"Rate limit exceeded: {rpm_limit} requests per minute allowed",
                    retry_after=retry_after,
                    error_type="rate_limit_exceeded",
                )
            q.append(now)

    def reset(self) -> None:
        with self._lock:
            self._windows.clear()


rate_limiter = SlidingWindowRateLimiter()


def check_team_budget(auth_ctx: dict[str, Any]) -> None:
    """Enforces per-team INR and token budgets before dispatching to a provider."""
    budget_inr: Optional[float] = auth_ctx.get("budget_inr")
    spent_inr: float = float(auth_ctx.get("spent_inr") or 0.0)
    if budget_inr is not None and spent_inr >= float(budget_inr):
        raise RateLimitExceeded(
            f"Team INR budget exceeded: spent ₹{spent_inr:.4f} of ₹{budget_inr:.4f}",
            retry_after=60,
            error_type="budget_exceeded",
        )

    budget_tokens: Optional[int] = auth_ctx.get("budget_tokens")
    spent_tokens: int = int(auth_ctx.get("spent_tokens") or 0)
    if budget_tokens is not None and spent_tokens >= int(budget_tokens):
        raise RateLimitExceeded(
            f"Team token budget exceeded: used {spent_tokens} of {budget_tokens} tokens",
            retry_after=60,
            error_type="budget_exceeded",
        )
