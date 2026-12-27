"""Runnable demo showing complexity routing, automatic fallback, & FinOps savings."""

from __future__ import annotations

from llm_router_lite import ModelRouter, ModelTarget


def main() -> None:
    router = ModelRouter(baseline_model="grok-3", failure_threshold=2, cooldown_seconds=60.0)
    calls = {"xai/grok-3-mini": 0}

    def mock_invoker(target: ModelTarget, prompt: str) -> str:
        if target.key == "xai/grok-3-mini":
            calls[target.key] += 1
            if calls[target.key] <= 2:
                raise ConnectionError("503 upstream overloaded")
        return f"[{target.key}] Completed response for: {prompt[:45]}..."

    prompts = [
        ("Classify sentiment: Love the product!", 0),
        ("Extract email from: Contact ops@datamatix.pro today.", 0),
        ("Summarize Q4 ARR growth in 2 sentences.", 0),
        (
            "Refactor this SQL JOIN and Python repository class with strict JSON Schema output:\n"
            "1. Eliminate N+1 queries\n2. Add retry backoff\n3. Handle edge cases",
            4,
        ),
        (
            "Prove the deadlock-freedom invariant for a distributed lock manager using first principles, "
            "derive counterexamples under network partitions, and design a formal security audit checklist.",
            7,
        ),
    ]

    for idx, (prompt, tools) in enumerate(prompts, start=1):
        res = router.route(prompt, mock_invoker, tool_count=tools, expected_output_tokens=300)
        fb = " (FALLBACK)" if res.fallback_used else ""
        print(
            f"#{idx} tier={res.classification.tier.value:<9} score={res.classification.score:>2} "
            f"-> {res.target.key:<24}{fb} | cost=${res.actual_cost_usd:.6f} saved=${res.saved_usd:.6f}"
        )

    rep = router.report()
    print("\n--- Savings Report ---")
    print(f"Total requests : {rep.total_requests} (fallbacks={rep.fallback_count})")
    print(f"Routed spend   : ${rep.total_actual_cost_usd:.6f}")
    print(f"Flagship spend : ${rep.total_baseline_cost_usd:.6f}")
    print(f"Total saved    : ${rep.total_saved_usd:.6f} ({rep.savings_pct:.1f}%)")


if __name__ == "__main__":
    main()
