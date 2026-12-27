"""llm-router-lite: Deterministic multi-model complexity router with fallback & SLOs."""

from .classifier import ClassificationResult, ComplexityTier, classify_prompt
from .router import (
    DEFAULT_MODELS,
    AllTargetsFailedError,
    AttemptRecord,
    CircuitState,
    LatencyCircuitBreaker,
    ModelRouter,
    ModelTarget,
    RoutingResult,
    SavingsReport,
    SimulationResult,
)

__all__ = [
    "AllTargetsFailedError",
    "AttemptRecord",
    "CircuitState",
    "ClassificationResult",
    "ComplexityTier",
    "DEFAULT_MODELS",
    "LatencyCircuitBreaker",
    "ModelRouter",
    "ModelTarget",
    "RoutingResult",
    "SavingsReport",
    "SimulationResult",
    "classify_prompt",
]
__version__ = "0.1.0"
