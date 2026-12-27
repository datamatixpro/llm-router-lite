"""Deterministic zero-LLM prompt complexity scorer."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum


class ComplexityTier(str, Enum):
    """Ordered prompt complexity tiers."""

    SIMPLE = "SIMPLE"
    MODERATE = "MODERATE"
    COMPLEX = "COMPLEX"
    REASONING = "REASONING"

    @property
    def rank(self) -> int:
        return _TIER_ORDER[self]


_TIER_ORDER: dict[ComplexityTier, int] = {
    ComplexityTier.SIMPLE: 0,
    ComplexityTier.MODERATE: 1,
    ComplexityTier.COMPLEX: 2,
    ComplexityTier.REASONING: 3,
}

_CODE_PATTERNS = (
    re.compile(r"```"),
    re.compile(r"\b(def|class|async|await|import|from|return|lambda|struct|interface|fn|SELECT|JOIN|GROUP BY)\b"),
    re.compile(r'(=>|::|->|\{\s*["\w]|;\s*$)'),
    re.compile(r"\b(traceback|stack\s*trace|exception|segfault|compiler|refactor|dockerfile|kubernetes)\b", re.I),
)

_MATH_PATTERNS = (
    re.compile(r"[∑∫∀∃≤≥≠±√λσπ]"),
    re.compile(r"\b(proof|theorem|lemma|derive|eigenvalue|integral|derivative|differential|matrix|bayesian|probability|combinatorics|optimization|o\([nlogk\s\*\^]+\))\b", re.I),
    re.compile(r"(\d+\s*[\^/*+-]\s*\d+\s*=|f\(x\)|P\([A-Z]\s*\|\s*[A-Z]\))"),
)

_JSON_SCHEMA_PATTERNS = (
    re.compile(r"\b(json\s*schema|strict\s*json|valid\s*json|pydantic|zod|openapi|graphql|protobuf|regex|xpath)\b", re.I),
    re.compile(r'"(type|properties|required|additionalProperties|items)"\s*:'),
)

_MULTI_STEP_PATTERNS = (
    re.compile(r"(?m)^\s*(\d+[\.\)]|[-*]\s+\[?\s*\]?)\s+"),
    re.compile(r"\b(step[\s-]by[\s-]step|first\b.*\bthen\b|trade[\s-]?offs?|compare\s+and\s+contrast|edge\s+cases?|migration\s+plan|architecture|root\s+cause|constraints?|must\s+not)\b", re.I | re.S),
)

_REASONING_PATTERNS = (
    re.compile(r"\b(prove|disprove|counterexample|formal\s+verification|game\s+theory|first\s+principles|adversarial|red[\s-]team|security\s+audit|threat\s+model|multi[\s-]hop|synthesize|diagnose|invariant|deadlock|race\s+condition)\b", re.I),
)


@dataclass(frozen=True)
class ClassificationResult:
    """Output of deterministic prompt complexity scoring."""

    tier: ComplexityTier
    score: int
    estimated_tokens: int
    signals: dict[str, int] = field(default_factory=dict)
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "tier": self.tier.value,
            "score": self.score,
            "estimated_tokens": self.estimated_tokens,
            "signals": dict(self.signals),
            "reasons": list(self.reasons),
        }


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~3.8 chars/token blended with words)."""
    if not text or not text.strip():
        return 0
    char_est = len(text) / 3.8
    word_est = len(text.split()) * 1.32
    return max(1, int(round((char_est + word_est) / 2.0)))


def classify_prompt(
    prompt: str,
    *,
    system_prompt: str = "",
    tool_count: int = 0,
    expected_output_tokens: int = 0,
) -> ClassificationResult:
    """Deterministically score prompt complexity on a 0-100 scale with zero LLM calls."""
    combined = f"{system_prompt}\n{prompt}".strip() if system_prompt else prompt.strip()
    est_tokens = estimate_tokens(combined)

    signals: dict[str, int] = {}
    reasons: list[str] = []

    if est_tokens <= 40:
        length_score = 2
    elif est_tokens <= 150:
        length_score = 7
    elif est_tokens <= 500:
        length_score = 13
    elif est_tokens <= 1500:
        length_score = 18
    else:
        length_score = 22
    if expected_output_tokens >= 1500:
        length_score = min(25, length_score + 4)
    signals["length"] = length_score
    if length_score >= 13:
        reasons.append(f"elevated context size (~{est_tokens} tokens)")

    code_hits = sum(len(p.findall(combined)) for p in _CODE_PATTERNS)
    code_score = min(22, int(round(math.log1p(code_hits) * 9.0))) if code_hits else 0
    signals["code_density"] = code_score
    if code_score >= 8:
        reasons.append(f"code/engineering signals ({code_hits} matches)")

    math_hits = sum(len(p.findall(combined)) for p in _MATH_PATTERNS)
    math_score = min(22, math_hits * 7) if math_hits else 0
    signals["math_logic"] = math_score
    if math_score >= 7:
        reasons.append(f"math/formal logic cues ({math_hits} matches)")

    schema_hits = sum(len(p.findall(combined)) for p in _JSON_SCHEMA_PATTERNS)
    schema_score = min(14, schema_hits * 6) if schema_hits else 0
    signals["structured_schema"] = schema_score
    if schema_score >= 6:
        reasons.append("strict structured/schema output constraints")

    list_items = len(_MULTI_STEP_PATTERNS[0].findall(combined))
    step_cues = len(_MULTI_STEP_PATTERNS[1].findall(combined))
    multi_step_score = min(18, min(10, list_items * 2) + min(12, step_cues * 4))
    signals["multi_step"] = multi_step_score
    if multi_step_score >= 6:
        reasons.append(f"multi-step constraints ({list_items} list items, {step_cues} cues)")

    reasoning_hits = sum(len(p.findall(combined)) for p in _REASONING_PATTERNS)
    reasoning_score = min(26, reasoning_hits * 9) if reasoning_hits else 0
    signals["reasoning_cues"] = reasoning_score
    if reasoning_score >= 9:
        reasons.append(f"deep reasoning triggers ({reasoning_hits} matches)")

    clamped_tools = max(0, int(tool_count))
    tool_score = min(24, clamped_tools * 4) if clamped_tools else 0
    signals["tool_schemas"] = tool_score
    if tool_score >= 8:
        reasons.append(f"high tool schema surface ({clamped_tools} tools)")

    raw_score = sum(signals.values())
    score = max(0, min(100, raw_score))

    if score <= 24:
        tier = ComplexityTier.SIMPLE
    elif score <= 50:
        tier = ComplexityTier.MODERATE
    elif score <= 74:
        tier = ComplexityTier.COMPLEX
    else:
        tier = ComplexityTier.REASONING

    if not reasons:
        reasons.append("short, direct prompt with no complex structural cues")

    return ClassificationResult(
        tier=tier,
        score=score,
        estimated_tokens=est_tokens,
        signals=signals,
        reasons=tuple(reasons),
    )
