"""Command-line interface for llm-router-lite."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .classifier import ComplexityTier
from .router import ModelRouter


def _cmd_route(args: argparse.Namespace) -> int:
    router = ModelRouter(baseline_model=args.baseline)
    sim = router.simulate(
        args.prompt,
        tool_count=args.tools,
        expected_output_tokens=args.output_tokens,
    )
    if args.json:
        print(json.dumps(sim.to_dict(), indent=2))
        return 0

    c = sim.classification
    print("llm-router-lite :: Deterministic Routing Decision")
    print("=" * 56)
    print(f"Tier             : {c.tier.value} (score {c.score}/100)")
    print(f"Estimated tokens : {sim.input_tokens} in / {sim.output_tokens} out")
    print(f"Selected model   : {sim.selected_target.key} (SLO <= {sim.selected_target.max_latency_ms:.0f} ms)")
    print(f"Fallback chain   : {' -> '.join(t.key for t in sim.fallback_chain)}")
    print(f"Routed cost      : ${sim.estimated_cost_usd:.6f}")
    print(f"Baseline ({router.baseline_target.model}): ${sim.baseline_cost_usd:.6f}")
    print(f"Est. savings     : ${sim.estimated_saved_usd:.6f} ({sim.savings_pct:.1f}%)")
    print(f"Signals          : {c.signals}")
    print(f"Reasons          : {'; '.join(c.reasons)}")
    return 0


def _cmd_bench_savings(args: argparse.Namespace) -> int:
    path = Path(args.prompts_jsonl)
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 2

    router = ModelRouter(baseline_model=args.baseline)
    tier_counts = {t.value: 0 for t in ComplexityTier}
    model_counts: dict[str, int] = {}
    total_routed = 0.0
    total_baseline = 0.0
    count = 0

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            prompt = str(row.get("prompt", ""))
            tools = int(row.get("tool_count", 0))
            out_tok = int(row.get("output_tokens", args.output_tokens))
            sim = router.simulate(prompt, tool_count=tools, expected_output_tokens=out_tok)
            count += 1
            tier_counts[sim.classification.tier.value] += 1
            model_counts[sim.selected_target.key] = model_counts.get(sim.selected_target.key, 0) + 1
            total_routed += sim.estimated_cost_usd
            total_baseline += sim.baseline_cost_usd

    saved = total_baseline - total_routed
    pct = (saved / total_baseline * 100.0) if total_baseline > 0 else 0.0
    summary = {
        "prompts_evaluated": count,
        "baseline_model": router.baseline_target.key,
        "tier_distribution": tier_counts,
        "model_distribution": model_counts,
        "routed_cost_usd": round(total_routed, 6),
        "baseline_cost_usd": round(total_baseline, 6),
        "saved_usd": round(saved, 6),
        "savings_pct": round(pct, 2),
    }

    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    print(f"llm-router-lite :: Benchmark Savings ({count} prompts)")
    print("=" * 56)
    print(f"Baseline flagship : {router.baseline_target.key}")
    print(f"Tier breakdown    : {tier_counts}")
    print(f"Model breakdown   : {model_counts}")
    print(f"All-flagship cost : ${total_baseline:.6f}")
    print(f"Routed cost       : ${total_routed:.6f}")
    print(f"Net savings       : ${saved:.6f} ({pct:.1f}%)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-router",
        description="Deterministic multi-model complexity router & cost-savings analyzer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_route = sub.add_parser("route", help="Classify and route a single prompt.")
    p_route.add_argument("--prompt", required=True, help="Prompt text to classify and route.")
    p_route.add_argument("--tools", type=int, default=0, help="Number of attached tool schemas.")
    p_route.add_argument("--output-tokens", type=int, default=300, help="Expected output tokens.")
    p_route.add_argument("--baseline", default="grok-3", help="Baseline flagship model for savings comparison.")
    p_route.add_argument("--json", action="store_true", help="Output JSON.")
    p_route.set_defaults(func=_cmd_route)

    p_bench = sub.add_parser("bench-savings", help="Benchmark cost savings over a JSONL prompt dataset.")
    p_bench.add_argument("prompts_jsonl", help="Path to JSONL file with {prompt, tool_count?, output_tokens?}.")
    p_bench.add_argument("--baseline", default="grok-3", help="Baseline flagship model.")
    p_bench.add_argument("--output-tokens", type=int, default=400, help="Default expected output tokens.")
    p_bench.add_argument("--json", action="store_true", help="Output JSON.")
    p_bench.set_defaults(func=_cmd_bench_savings)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
