"""Multi-model router with ordered fallback, latency SLO circuit-breaker, & FinOps tracking."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable

from .classifier import ClassificationResult, ComplexityTier, classify_prompt


class AllTargetsFailedError(RuntimeError):
    """Raised when every candidate model target fails for a routed request."""

    def __init__(self, message: str, attempts: list["AttemptRecord"]) -> None:
        super().__init__(message)
        self.attempts = attempts


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


@dataclass(frozen=True)
class ModelTarget:
    """Configuration for a single routable LLM target."""

    provider: str
    model: str
    input_cost_per_1m: float
    output_cost_per_1m: float
    max_latency_ms: float
    tiers: tuple[ComplexityTier, ...]
    priority: int = 10

    @property
    def key(self) -> str:
        return f"{self.provider}/{self.model}"

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            (max(0, input_tokens) / 1_000_000.0) * self.input_cost_per_1m
            + (max(0, output_tokens) / 1_000_000.0) * self.output_cost_per_1m
        )


DEFAULT_MODELS: tuple[ModelTarget, ...] = (
    ModelTarget(
        provider="xai",
        model="grok-3-mini",
        input_cost_per_1m=0.30,
        output_cost_per_1m=0.50,
        max_latency_ms=1200.0,
        tiers=(ComplexityTier.SIMPLE, ComplexityTier.MODERATE),
        priority=1,
    ),
    ModelTarget(
        provider="google",
        model="gemini-2.5-flash",
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
        max_latency_ms=1400.0,
        tiers=(ComplexityTier.SIMPLE, ComplexityTier.MODERATE),
        priority=2,
    ),
    ModelTarget(
        provider="openai",
        model="gpt-4o-mini",
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
        max_latency_ms=1500.0,
        tiers=(ComplexityTier.SIMPLE, ComplexityTier.MODERATE),
        priority=3,
    ),
    ModelTarget(
        provider="xai",
        model="grok-3",
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        max_latency_ms=4000.0,
        tiers=(ComplexityTier.MODERATE, ComplexityTier.COMPLEX, ComplexityTier.REASONING),
        priority=1,
    ),
    ModelTarget(
        provider="anthropic",
        model="claude-sonnet-4",
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        max_latency_ms=4500.0,
        tiers=(ComplexityTier.COMPLEX, ComplexityTier.REASONING),
        priority=2,
    ),
    ModelTarget(
        provider="openai",
        model="o3-mini",
        input_cost_per_1m=1.10,
        output_cost_per_1m=4.40,
        max_latency_ms=8000.0,
        tiers=(ComplexityTier.REASONING,),
        priority=1,
    ),
    ModelTarget(
        provider="anthropic",
        model="claude-opus-4",
        input_cost_per_1m=15.00,
        output_cost_per_1m=75.00,
        max_latency_ms=10000.0,
        tiers=(ComplexityTier.REASONING,),
        priority=3,
    ),
)


class LatencyCircuitBreaker:
    """Tracks per-target failures and latency SLO breaches with cooldown recovery."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        slo_breach_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        window_size: int = 20,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.slo_breach_threshold = max(1, slo_breach_threshold)
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self._clock = clock or time.monotonic
        self._consecutive_failures: dict[str, int] = {}
        self._consecutive_slo_breaches: dict[str, int] = {}
        self._opened_until: dict[str, float] = {}
        self._latencies: dict[str, deque[float]] = {}
        self._window_size = max(1, window_size)

    def state(self, target_key: str) -> CircuitState:
        until = self._opened_until.get(target_key)
        if until is None:
            return CircuitState.CLOSED
        if self._clock() < until:
            return CircuitState.OPEN
        return CircuitState.HALF_OPEN

    def is_available(self, target_key: str) -> bool:
        return self.state(target_key) != CircuitState.OPEN

    def record_success(self, target: ModelTarget, latency_ms: float) -> bool:
        """Record a successful call. Returns True if latency breached target SLO."""
        key = target.key
        self._consecutive_failures[key] = 0
        history = self._latencies.setdefault(key, deque(maxlen=self._window_size))
        history.append(latency_ms)

        breached = latency_ms > target.max_latency_ms
        if breached:
            count = self._consecutive_slo_breaches.get(key, 0) + 1
            self._consecutive_slo_breaches[key] = count
            if count >= self.slo_breach_threshold:
                self._opened_until[key] = self._clock() + self.cooldown_seconds
        else:
            self._consecutive_slo_breaches[key] = 0
            self._opened_until.pop(key, None)
        return breached

    def record_failure(self, target: ModelTarget) -> None:
        key = target.key
        count = self._consecutive_failures.get(key, 0) + 1
        self._consecutive_failures[key] = count
        if count >= self.failure_threshold:
            self._opened_until[key] = self._clock() + self.cooldown_seconds

    def p95_latency_ms(self, target_key: str) -> float | None:
        history = self._latencies.get(target_key)
        if not history:
            return None
        ordered = sorted(history)
        idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
        return ordered[idx]


@dataclass(frozen=True)
class AttemptRecord:
    target_key: str
    success: bool
    latency_ms: float
    slo_breached: bool = False
    error: str | None = None


@dataclass(frozen=True)
class RoutingResult:
    response: Any
    target: ModelTarget
    classification: ClassificationResult
    latency_ms: float
    attempts: tuple[AttemptRecord, ...]
    input_tokens: int
    output_tokens: int
    actual_cost_usd: float
    baseline_cost_usd: float
    saved_usd: float
    fallback_used: bool
    slo_breached: bool


@dataclass(frozen=True)
class SimulationResult:
    classification: ClassificationResult
    selected_target: ModelTarget
    fallback_chain: tuple[ModelTarget, ...]
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    baseline_cost_usd: float
    estimated_saved_usd: float
    savings_pct: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification.to_dict(),
            "selected_target": self.selected_target.key,
            "fallback_chain": [t.key for t in self.fallback_chain],
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "baseline_cost_usd": round(self.baseline_cost_usd, 6),
            "estimated_saved_usd": round(self.estimated_saved_usd, 6),
            "savings_pct": round(self.savings_pct, 2),
        }


@dataclass(frozen=True)
class SavingsReport:
    total_requests: int
    tier_counts: dict[str, int]
    model_counts: dict[str, int]
    fallback_count: int
    slo_breaches: int
    total_actual_cost_usd: float
    total_baseline_cost_usd: float
    total_saved_usd: float
    savings_pct: float
    avg_latency_ms: float

    def to_dict(self) -> dict[str, object]:
        return {
            "total_requests": self.total_requests,
            "tier_counts": dict(self.tier_counts),
            "model_counts": dict(self.model_counts),
            "fallback_count": self.fallback_count,
            "slo_breaches": self.slo_breaches,
            "total_actual_cost_usd": round(self.total_actual_cost_usd, 6),
            "total_baseline_cost_usd": round(self.total_baseline_cost_usd, 6),
            "total_saved_usd": round(self.total_saved_usd, 6),
            "savings_pct": round(self.savings_pct, 2),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
        }


class ModelRouter:
    """Deterministic multi-model router with fallback, SLO circuit-breaker, & cost analytics."""

    def __init__(
        self,
        targets: Iterable[ModelTarget] = DEFAULT_MODELS,
        *,
        baseline_model: str = "grok-3",
        failure_threshold: int = 3,
        slo_breach_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._targets: tuple[ModelTarget, ...] = tuple(targets)
        if not self._targets:
            raise ValueError("ModelRouter requires at least one ModelTarget.")
        self._clock = clock or time.monotonic
        self.breaker = LatencyCircuitBreaker(
            failure_threshold=failure_threshold,
            slo_breach_threshold=slo_breach_threshold,
            cooldown_seconds=cooldown_seconds,
            clock=self._clock,
        )
        self._baseline = self._resolve_baseline(baseline_model)
        self._tier_counts: dict[str, int] = {t.value: 0 for t in ComplexityTier}
        self._model_counts: dict[str, int] = {}
        self._total_requests = 0
        self._fallback_count = 0
        self._slo_breaches = 0
        self._total_actual_cost = 0.0
        self._total_baseline_cost = 0.0
        self._total_latency_ms = 0.0

    def _resolve_baseline(self, baseline_model: str) -> ModelTarget:
        for t in self._targets:
            if t.model == baseline_model or t.key == baseline_model:
                return t
        return max(self._targets, key=lambda t: t.input_cost_per_1m + t.output_cost_per_1m)

    @property
    def baseline_target(self) -> ModelTarget:
        return self._baseline

    def select_candidates(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        tool_count: int = 0,
        expected_output_tokens: int = 256,
        min_tier: ComplexityTier | None = None,
    ) -> tuple[ClassificationResult, list[ModelTarget]]:
        """Classify prompt and return ordered fallback candidates respecting open circuits."""
        classification = classify_prompt(
            prompt,
            system_prompt=system_prompt,
            tool_count=tool_count,
            expected_output_tokens=expected_output_tokens,
        )
        effective_tier = classification.tier
        if min_tier is not None and min_tier.rank > effective_tier.rank:
            effective_tier = min_tier

        exact = [t for t in self._targets if effective_tier in t.tiers]
        higher = [
            t
            for t in self._targets
            if t not in exact and any(tt.rank > effective_tier.rank for tt in t.tiers)
        ]
        exact.sort(key=lambda t: (t.priority, t.input_cost_per_1m + t.output_cost_per_1m))
        higher.sort(key=lambda t: (min(tt.rank for tt in t.tiers), t.priority, t.input_cost_per_1m))
        ordered = exact + higher
        if not ordered:
            ordered = sorted(self._targets, key=lambda t: t.priority)

        available = [t for t in ordered if self.breaker.is_available(t.key)]
        candidates = available if available else ordered
        return classification, candidates

    def simulate(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        tool_count: int = 0,
        expected_output_tokens: int = 256,
        min_tier: ComplexityTier | None = None,
    ) -> SimulationResult:
        """Dry-run routing decision and cost-savings estimate without invoking an LLM."""
        classification, candidates = self.select_candidates(
            prompt,
            system_prompt=system_prompt,
            tool_count=tool_count,
            expected_output_tokens=expected_output_tokens,
            min_tier=min_tier,
        )
        selected = candidates[0]
        in_tok = max(1, classification.estimated_tokens)
        out_tok = max(1, expected_output_tokens)
        est_cost = selected.estimate_cost(in_tok, out_tok)
        base_cost = self._baseline.estimate_cost(in_tok, out_tok)
        saved = base_cost - est_cost
        pct = (saved / base_cost * 100.0) if base_cost > 0 else 0.0
        return SimulationResult(
            classification=classification,
            selected_target=selected,
            fallback_chain=tuple(candidates),
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=est_cost,
            baseline_cost_usd=base_cost,
            estimated_saved_usd=saved,
            savings_pct=pct,
        )

    def route(
        self,
        prompt: str,
        invoker: Callable[[ModelTarget, str], Any],
        *,
        system_prompt: str = "",
        tool_count: int = 0,
        expected_output_tokens: int = 256,
        min_tier: ComplexityTier | None = None,
    ) -> RoutingResult:
        """Route prompt through candidate chain with automatic fallback and metrics."""
        classification, candidates = self.select_candidates(
            prompt,
            system_prompt=system_prompt,
            tool_count=tool_count,
            expected_output_tokens=expected_output_tokens,
            min_tier=min_tier,
        )

        attempts: list[AttemptRecord] = []
        for idx, target in enumerate(candidates):
            start = self._clock()
            try:
                response = invoker(target, prompt)
            except Exception as exc:  # noqa: BLE001
                elapsed_ms = (self._clock() - start) * 1000.0
                self.breaker.record_failure(target)
                attempts.append(
                    AttemptRecord(
                        target_key=target.key,
                        success=False,
                        latency_ms=elapsed_ms,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue

            elapsed_ms = (self._clock() - start) * 1000.0
            slo_breached = self.breaker.record_success(target, elapsed_ms)
            attempts.append(
                AttemptRecord(
                    target_key=target.key,
                    success=True,
                    latency_ms=elapsed_ms,
                    slo_breached=slo_breached,
                )
            )

            in_tok = max(1, classification.estimated_tokens)
            out_tok = self._infer_output_tokens(response, expected_output_tokens)
            actual_cost = target.estimate_cost(in_tok, out_tok)
            base_cost = self._baseline.estimate_cost(in_tok, out_tok)
            saved = base_cost - actual_cost
            fallback_used = idx > 0

            self._total_requests += 1
            self._tier_counts[classification.tier.value] = (
                self._tier_counts.get(classification.tier.value, 0) + 1
            )
            self._model_counts[target.key] = self._model_counts.get(target.key, 0) + 1
            if fallback_used:
                self._fallback_count += 1
            if slo_breached:
                self._slo_breaches += 1
            self._total_actual_cost += actual_cost
            self._total_baseline_cost += base_cost
            self._total_latency_ms += elapsed_ms

            return RoutingResult(
                response=response,
                target=target,
                classification=classification,
                latency_ms=elapsed_ms,
                attempts=tuple(attempts),
                input_tokens=in_tok,
                output_tokens=out_tok,
                actual_cost_usd=actual_cost,
                baseline_cost_usd=base_cost,
                saved_usd=saved,
                fallback_used=fallback_used,
                slo_breached=slo_breached,
            )

        raise AllTargetsFailedError(
            f"All {len(candidates)} candidate targets failed for tier {classification.tier.value}.",
            attempts=attempts,
        )

    @staticmethod
    def _infer_output_tokens(response: Any, default: int) -> int:
        if isinstance(response, dict) and isinstance(response.get("output_tokens"), int):
            return max(1, int(response["output_tokens"]))
        if isinstance(response, str) and response.strip():
            return max(1, int(round(len(response) / 3.8)))
        return max(1, default)

    def report(self) -> SavingsReport:
        saved = self._total_baseline_cost - self._total_actual_cost
        pct = (saved / self._total_baseline_cost * 100.0) if self._total_baseline_cost > 0 else 0.0
        avg_lat = (self._total_latency_ms / self._total_requests) if self._total_requests else 0.0
        return SavingsReport(
            total_requests=self._total_requests,
            tier_counts=dict(self._tier_counts),
            model_counts=dict(self._model_counts),
            fallback_count=self._fallback_count,
            slo_breaches=self._slo_breaches,
            total_actual_cost_usd=self._total_actual_cost,
            total_baseline_cost_usd=self._total_baseline_cost,
            total_saved_usd=saved,
            savings_pct=pct,
            avg_latency_ms=avg_lat,
        )

    def reset_metrics(self) -> None:
        self._tier_counts = {t.value: 0 for t in ComplexityTier}
        self._model_counts = {}
        self._total_requests = 0
        self._fallback_count = 0
        self._slo_breaches = 0
        self._total_actual_cost = 0.0
        self._total_baseline_cost = 0.0
        self._total_latency_ms = 0.0
