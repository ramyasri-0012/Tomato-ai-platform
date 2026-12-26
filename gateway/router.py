"""Routing policies, A/B traffic splitting, retries with backoff, and per-provider circuit breaker."""

import asyncio
import random
import time
from dataclasses import dataclass
from typing import Any, Optional

from gateway.providers import ProviderError
from shared.config import MODEL_BY_NAME, MODEL_CATALOG, ModelSpec, settings


@dataclass
class CircuitState:
    state: str = "CLOSED"  # CLOSED, OPEN, HALF_OPEN
    failures: int = 0
    opened_at: float = 0.0


class CircuitBreakerRegistry:
    """Manages per-provider circuit breakers (Closed -> Open -> Half-Open)."""

    def __init__(self, failure_threshold: int = settings.CB_FAILURE_THRESHOLD, recovery_timeout: float = settings.CB_RECOVERY_TIMEOUT_SECONDS):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._states: dict[str, CircuitState] = {}

    def _get(self, provider: str) -> CircuitState:
        if provider not in self._states:
            self._states[provider] = CircuitState()
        return self._states[provider]

    def allow_request(self, provider: str) -> bool:
        cs = self._get(provider)
        if cs.state == "CLOSED":
            return True
        if cs.state == "OPEN":
            if (time.monotonic() - cs.opened_at) >= self.recovery_timeout:
                cs.state = "HALF_OPEN"
                return True
            return False
        # HALF_OPEN allows probe
        return True

    def record_success(self, provider: str) -> None:
        cs = self._get(provider)
        cs.state = "CLOSED"
        cs.failures = 0
        cs.opened_at = 0.0

    def record_failure(self, provider: str) -> None:
        cs = self._get(provider)
        cs.failures += 1
        if cs.state == "HALF_OPEN" or cs.failures >= self.failure_threshold:
            cs.state = "OPEN"
            cs.opened_at = time.monotonic()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return {
            p: {"state": cs.state, "failures": cs.failures, "opened_at": cs.opened_at}
            for p, cs in self._states.items()
        }

    def reset(self) -> None:
        self._states.clear()


circuit_breakers = CircuitBreakerRegistry()


def normalize_policy(policy: Optional[str]) -> str:
    p = (policy or "cheapest").strip().lower().replace(" ", "_")
    if p in ("cheapest", "cost", "low_cost"):
        return "cheapest"
    if p in ("fastest", "latency", "low_latency"):
        return "fastest"
    if p in ("best_quality", "quality", "best"):
        return "best_quality"
    return "cheapest"


def rank_models(policy: str) -> list[ModelSpec]:
    p = normalize_policy(policy)
    if p == "fastest":
        return sorted(MODEL_CATALOG, key=lambda m: m.avg_latency_ms)
    if p == "best_quality":
        return sorted(MODEL_CATALOG, key=lambda m: m.quality_score, reverse=True)
    return sorted(MODEL_CATALOG, key=lambda m: (m.input_inr_per_1k + m.output_inr_per_1k))


def select_candidates(
    requested_model: str,
    team_policy: str,
    ab_config: Optional[dict[str, Any]] = None,
) -> tuple[list[ModelSpec], Optional[str]]:
    """Returns ordered candidate ModelSpecs and optional A/B variant name."""
    ranked = rank_models(team_policy)
    ab_variant: Optional[str] = None

    # Explicit known model requested
    if requested_model in MODEL_BY_NAME:
        primary = MODEL_BY_NAME[requested_model]
        # Fallbacks: prefer other providers first, then remaining models
        others = [m for m in ranked if m.model != primary.model and m.provider != primary.provider]
        same_prov = [m for m in ranked if m.model != primary.model and m.provider == primary.provider]
        return [primary] + others + same_prov, None

    # Unknown / "auto" model -> check A/B routing if configured
    if ab_config and isinstance(ab_config.get("variants"), list) and ab_config["variants"]:
        variants = ab_config["variants"]
        weights = [float(v.get("weight", 1.0)) for v in variants]
        chosen = random.choices(variants, weights=weights, k=1)[0]
        ab_variant = chosen.get("name")
        chosen_model_name = chosen.get("model")
        if chosen_model_name in MODEL_BY_NAME:
            primary = MODEL_BY_NAME[chosen_model_name]
            others = [m for m in ranked if m.model != primary.model and m.provider != primary.provider]
            same_prov = [m for m in ranked if m.model != primary.model and m.provider == primary.provider]
            return [primary] + others + same_prov, ab_variant

    return ranked, ab_variant


def parse_chaos_providers(chaos_header: Optional[str]) -> set[str]:
    if not chaos_header:
        return set()
    blocked = set()
    for part in chaos_header.split(","):
        part = part.strip()
        if part.startswith("fail-provider="):
            name = part.split("=", 1)[1].strip().lower()
            if name:
                blocked.add(name)
    return blocked


async def execute_with_resilience(
    candidates: list[ModelSpec],
    call_fn,
    chaos_providers: Optional[set[str]] = None,
    max_retries_per_provider: int = 1,
) -> tuple[Any, ModelSpec, bool]:
    """
    Executes call_fn(model_spec) across candidate models with retries, backoff,
    circuit breakers, and chaos handling. Returns (result, used_model_spec, fallback_used).
    """
    chaos = chaos_providers or set()
    last_err: Optional[Exception] = None
    attempted_providers: set[str] = set()

    for idx, spec in enumerate(candidates):
        if spec.provider in chaos:
            last_err = ProviderError(spec.provider, 503, f"Chaos failure injected for {spec.provider}")
            attempted_providers.add(spec.provider)
            continue

        if not circuit_breakers.allow_request(spec.provider):
            last_err = ProviderError(spec.provider, 503, f"Circuit breaker OPEN for {spec.provider}")
            attempted_providers.add(spec.provider)
            continue

        for attempt in range(max_retries_per_provider + 1):
            try:
                res = await call_fn(spec)
                circuit_breakers.record_success(spec.provider)
                fallback_used = idx > 0 or len(attempted_providers) > 0
                return res, spec, fallback_used
            except ProviderError as exc:
                last_err = exc
                if exc.status_code in (429, 500, 502, 503, 504) and attempt < max_retries_per_provider:
                    await asyncio.sleep(0.03 * (2 ** attempt))
                    continue
                circuit_breakers.record_failure(spec.provider)
                attempted_providers.add(spec.provider)
                break
            except Exception as exc:
                last_err = ProviderError(spec.provider, 502, str(exc))
                circuit_breakers.record_failure(spec.provider)
                attempted_providers.add(spec.provider)
                break

    if isinstance(last_err, ProviderError):
        raise last_err
    raise ProviderError("gateway", 503, "All providers unavailable")
