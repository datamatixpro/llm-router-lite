# llm-router-lite

**Zero-Dependency Deterministic Multi-Model Complexity Router with Automatic Fallback, Latency SLO Circuit-Breakers, & Cost-Savings Analytics.**

Built by [Datamatix.pro](https://datamatix.pro) — Forward-Deployed AI Engineering for production agentic systems.

---

## Why `llm-router-lite`?

Sending every classification, extraction, and formatting prompt to a flagship reasoning model burns 60–95% of your LLM budget unnecessarily — while relying on a *second* LLM just to route prompts adds latency, cost, and non-determinism.

`llm-router-lite` solves this in **pure Python 3.10+ stdlib** (zero runtime dependencies):

- **Sub-millisecond deterministic complexity scoring** (`SIMPLE` / `MODERATE` / `COMPLEX` / `REASONING`, `0–100`) across 7 structural signals (token volume, code density, math/formal logic, JSON/schema constraints, multi-step instructions, deep reasoning cues, and tool schema count).
- **Ordered automatic fallback** across providers/models on upstream errors or timeouts.
- **Latency SLO circuit-breaker** that trips open on consecutive errors or SLO breaches and self-heals via `HALF_OPEN` probes after cooldown.
- **Real-time FinOps savings ledger** comparing actual routed spend against an all-flagship baseline.

## Architecture

```mermaid
flowchart LR
    P[Incoming Prompt + Tool Count] --> C[Deterministic Complexity Classifier<br/>0-100 Score · Zero LLM Calls]
    C -->|SIMPLE / MODERATE| T1[Fast Tier<br/>grok-3-mini · gemini-2.5-flash · gpt-4o-mini]
    C -->|COMPLEX| T2[Frontier Tier<br/>grok-3 · claude-sonnet-4]
    C -->|REASONING| T3[Deep Reasoning Tier<br/>o3-mini · grok-3 · claude-opus-4]
    T1 & T2 & T3 --> CB{Latency SLO & Error<br/>Circuit Breaker}
    CB -->|Healthy| EXEC[Invoke Primary Target]
    CB -->|Open / Error| FB[Ordered Fallback Chain]
    EXEC & FB --> FIN[Savings Analytics<br/>Actual vs Flagship Baseline]
```

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
python examples/router_demo.py
```

### Python API

```python
from llm_router_lite import ModelRouter, ModelTarget

router = ModelRouter(baseline_model="grok-3", failure_threshold=2, cooldown_seconds=30.0)

def call_provider(target: ModelTarget, prompt: str) -> str:
    # Wire your xAI / OpenAI / Anthropic / Google SDK here
    return f"Response from {target.key}"

result = router.route(
    "Extract the invoice number and total from: Invoice #INV-9021 ($1,450.00)",
    call_provider,
    expected_output_tokens=120,
)
print(result.classification.tier, result.target.key, f"saved ${result.saved_usd:.6f}")
print(router.report().to_dict())
```

## CLI Usage & Real Output

### Route a single prompt

```bash
llm-router route --prompt "Refactor this Python async worker pool with strict JSON Schema validation and edge case handling." --tools 3
```

```text
llm-router-lite :: Deterministic Routing Decision
========================================================
Tier             : MODERATE (score 34/100)
Estimated tokens : 23 in / 300 out
Selected model   : xai/grok-3-mini (SLO <= 1200 ms)
Fallback chain   : xai/grok-3-mini -> xai/grok-3 -> google/gemini-2.5-flash -> openai/gpt-4o-mini -> anthropic/claude-sonnet-4 -> openai/o3-mini -> anthropic/claude-opus-4
Routed cost      : $0.000157
Baseline (grok-3): $0.004569
Est. savings     : $0.004412 (96.6%)
Signals          : {'length': 2, 'code_density': 10, 'math_logic': 0, 'structured_schema': 6, 'multi_step': 4, 'reasoning_cues': 0, 'tool_schemas': 12}
Reasons          : code/engineering signals (2 matches); strict structured/schema output constraints; high tool schema surface (3 tools)
```

### Benchmark savings on a JSONL workload

```bash
llm-router bench-savings examples/sample_prompts.jsonl
```

```text
llm-router-lite :: Benchmark Savings (6 prompts)
========================================================
Baseline flagship : xai/grok-3
Tier breakdown    : {'SIMPLE': 4, 'MODERATE': 1, 'COMPLEX': 1, 'REASONING': 0}
Model breakdown   : {'xai/grok-3-mini': 5, 'xai/grok-3': 1}
All-flagship cost : $0.034752
Routed cost       : $0.018736
Net savings       : $0.016016 (46.1%)
```

## License

Apache-2.0 — see [LICENSE](LICENSE).

---

Maintained by **[Datamatix.pro](https://datamatix.pro)** — Production Agentic AI Engineering & Affiliated Infrastructure.

---

## Enterprise, Pro Packs & Forward-Deployed Engineering

**Start free. Deploy with an engineering partner.** The single-node `llm-router-lite` engine is open source under the [Apache License 2.0](LICENSE), and you can use, modify, and self-host it under those terms.

When your team needs to tune model routing with live provider telemetry and cost reporting, **[Datamatix.pro](https://datamatix.pro/)** offers commercial Pro Packs, ready-to-deploy governed agent kits, and **14-day Forward-Deployed Engineering sprints** that take a scoped workflow from discovery to production.

- **AI FinOps Cost-Cutter:** [Discuss a Pro Pack or enterprise deployment](mailto:info@datamatix.pro?subject=llm-router-lite%20-%20Enterprise%20inquiry).
- **Related DMX Pack:** [Agentic ROI Calculator & Unit-Economics Kit](https://datamatix.pro/product/agentic-roi-calculator/).
- **Explore the stack:** [All nine Datamatix.pro open-core engines](https://github.com/datamatixpro/datamatixpro).
- **Talk to engineering:** [info@datamatix.pro](mailto:info@datamatix.pro) · [datamatix.pro](https://datamatix.pro/)
