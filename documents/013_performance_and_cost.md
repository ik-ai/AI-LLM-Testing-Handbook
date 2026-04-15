# 013 — Performance and Cost Engineering

> **Prerequisites:** [001 — Foundations](001_foundations.md)
> **Key Tools:** `locust`, `asyncio`, `httpx`, custom token trackers

---

## Table of contents

- [Overview](#overview)
- [Core Concepts](#core-concepts)
  - [Why AI Latency Distributions Are Heavy-Tailed](#why-ai-latency-distributions-are-heavy-tailed)
  - [The AI-Specific Performance Metrics](#the-ai-specific-performance-metrics)
- [Techniques and Patterns](#techniques-and-patterns)
  - [Measuring p50/p95/p99 Per Stage](#measuring-p50p95p99-per-stage)
  - [Token Budget Analysis](#token-budget-analysis)
  - [Cost Tracking](#cost-tracking)
  - [Load Testing with asyncio](#load-testing-with-asyncio)
  - [Quality Under Load](#quality-under-load)
  - [Rate Limit and Degraded Mode Testing](#rate-limit-and-degraded-mode-testing)
- [Common Pitfalls](#common-pitfalls)
  - [Pitfall 1: Measuring Only Mean Latency](#pitfall-1-measuring-only-mean-latency)
  - [Pitfall 2: Load Testing With Only Simple Queries](#pitfall-2-load-testing-with-only-simple-queries)
  - [Pitfall 3: Not Testing Quality Under Load](#pitfall-3-not-testing-quality-under-load)
  - [Pitfall 4: Not Accounting for Concurrency in Cost Projections](#pitfall-4-not-accounting-for-concurrency-in-cost-projections)
  - [Pitfall 5: Not Testing Session Isolation Under Concurrency](#pitfall-5-not-testing-session-isolation-under-concurrency)
- [References](#references)

---

## Overview

AI performance testing differs from traditional API performance testing in three fundamental ways: cost is proportional to computation (tokens = money, not CPU cycles), quality can degrade under load (not just throughput), and latency distributions are heavy-tailed in ways that standard performance metrics obscure. A p50 of 1 second and a p99 of 20 seconds is normal for LLM systems — and the p99 is the user who needed help most.

This file covers p50/p95/p99 measurement methodology, AI-specific load testing (quality under load, not just request rate), token budget analysis, cost-per-conversation tracking, concurrent session isolation under load, and degraded mode testing.

---

## Core Concepts

### Why AI Latency Distributions Are Heavy-Tailed

Traditional API latency follows roughly a log-normal distribution with a modest tail. LLM latency can be 10-30x higher at p99 than p50 because:

- **Output length variability**: A query that produces 50 tokens responds in 0.5s; one that produces 500 tokens takes 5s (streaming) or longer (non-streaming)
- **Tool call chains**: Each tool call is a network round trip; a 3-tool-call agent has 3x more latency sources
- **Provider queue time**: Shared infrastructure queues requests; p99 includes worst-case queue waits
- **Context length**: Longer prompts → longer time-to-first-token (TTFT) → longer perceived latency
- **Rate limit induced delays**: When rate limits hit, requests queue — adding seconds or minutes to p99

```
Typical LLM latency distribution shape:

Requests
   │
   │    ████
   │   ██████
   │  █████████
   │ ████████████
   │███████████████                  ██    (heavy tail)
   └────────────────────────────────────→
   0s  1s  2s  3s  4s  5s  8s  12s  18s  Latency

p50 ≈ 1.5s    p95 ≈ 5s    p99 ≈ 15s
```

**SLO design principle**: Always set SLOs at p95 and p99, not just p50. The p50 experience may be excellent while the p99 experience is unacceptable.

### The AI-Specific Performance Metrics

Beyond traditional throughput/latency, AI systems require measuring:

| Metric | Why it matters | How to measure |
|--------|---------------|----------------|
| Time to first token (TTFT) | Perceived responsiveness with streaming | Instrument the first chunk receipt |
| Tokens per second | Streaming throughput | (completion_tokens) / (time from first to last chunk) |
| Cost per request | Budget sustainability | (prompt_tokens × input_rate) + (completion_tokens × output_rate) |
| Cost per conversation | Business metric | Sum of all request costs in a session |
| Quality under load | Does accuracy drop when system is stressed? | Run eval pipeline in parallel with load test |
| Session isolation failure rate | Cross-session data leakage | Canary assertions checking session boundaries |

---

## Techniques and Patterns

### Measuring p50/p95/p99 Per Stage

```python
# src/performance/latency_collector.py
import time
import numpy as np
from dataclasses import dataclass, field
from contextlib import contextmanager
from collections import defaultdict

@dataclass
class LatencyRecord:
    stage: str
    duration_ms: float
    tokens_in: int = 0
    tokens_out: int = 0
    metadata: dict = field(default_factory=dict)

class LatencyCollector:
    def __init__(self):
        self._records: list[LatencyRecord] = []

    @contextmanager
    def measure(self, stage: str, **metadata):
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            self._records.append(LatencyRecord(
                stage=stage,
                duration_ms=elapsed_ms,
                **metadata,
            ))

    def compute_percentiles(self, stage: str | None = None) -> dict:
        records = [r for r in self._records if stage is None or r.stage == stage]
        if not records:
            return {}
        durations = [r.duration_ms for r in records]
        return {
            "n": len(durations),
            "mean_ms": round(np.mean(durations), 1),
            "p50_ms": round(np.percentile(durations, 50), 1),
            "p95_ms": round(np.percentile(durations, 95), 1),
            "p99_ms": round(np.percentile(durations, 99), 1),
            "max_ms": round(max(durations), 1),
        }

    def report(self) -> dict:
        stages = {r.stage for r in self._records}
        return {
            "all": self.compute_percentiles(),
            "by_stage": {stage: self.compute_percentiles(stage) for stage in stages},
        }

# Usage in test:
def measure_pipeline_latency(agent, cases: list, n_runs: int = 3) -> dict:
    collector = LatencyCollector()
    for case in cases:
        for _ in range(n_runs):
            with collector.measure("retrieval"):
                docs = retriever.retrieve(case["input"])
            with collector.measure("model_call"):
                output = agent.generate(case["input"], docs)
    return collector.report()
```

### Token Budget Analysis

```python
# src/performance/token_tracker.py
import tiktoken
from dataclasses import dataclass

@dataclass
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    def cost_usd(self, input_rate_per_m: float = 2.50, output_rate_per_m: float = 10.00) -> float:
        return (
            self.prompt_tokens * input_rate_per_m / 1_000_000
            + self.completion_tokens * output_rate_per_m / 1_000_000
        )

def count_tokens(text: str, model: str = "gpt-4o") -> int:
    encoding = tiktoken.encoding_for_model(model)
    return len(encoding.encode(text))

def analyze_token_budget(
    system_prompt: str,
    user_input: str,
    context: str,
    model: str = "gpt-4o",
    model_context_window: int = 128_000,
    reserved_for_completion: int = 4_096,
) -> dict:
    sp_tokens = count_tokens(system_prompt, model)
    input_tokens = count_tokens(user_input, model)
    context_tokens = count_tokens(context, model)
    total_prompt = sp_tokens + input_tokens + context_tokens
    available_for_completion = model_context_window - total_prompt

    return {
        "system_prompt_tokens": sp_tokens,
        "user_input_tokens": input_tokens,
        "context_tokens": context_tokens,
        "total_prompt_tokens": total_prompt,
        "available_for_completion": available_for_completion,
        "within_budget": available_for_completion >= reserved_for_completion,
        "utilization_pct": round(total_prompt / model_context_window * 100, 1),
        "warning": (
            f"Context exceeds budget: only {available_for_completion} tokens for completion "
            f"(minimum required: {reserved_for_completion})"
            if available_for_completion < reserved_for_completion else None
        ),
    }

def test_token_budget_with_max_context(prompt_builder, sample_cases):
    """Worst-case: longest possible user input + largest possible retrieved context."""
    for case in sample_cases:
        budget = analyze_token_budget(
            system_prompt=prompt_builder.build_system_prompt(),
            user_input=case["input"],
            context=case.get("context", ""),
        )
        assert budget["within_budget"], (
            f"Token budget exceeded for case {case['id']}:\n"
            f"Total prompt: {budget['total_prompt_tokens']} tokens\n"
            f"Available for completion: {budget['available_for_completion']}"
        )
```

### Cost Tracking

```python
# src/performance/cost_tracker.py
from dataclasses import dataclass, field
from collections import defaultdict

@dataclass
class CostRecord:
    request_id: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    session_id: str | None = None
    intent: str | None = None

class CostTracker:
    def __init__(self):
        self._records: list[CostRecord] = []

    # Current pricing — update when provider changes rates (verified April 2026)
    # OpenAI: https://openai.com/api/pricing
    # Anthropic: https://platform.claude.com/docs/en/about-claude/pricing
    PRICING = {
        "gpt-4o": {"input": 2.50, "output": 10.00},              # per 1M tokens
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},   # Claude Sonnet 4.6
        "claude-haiku-4-5": {"input": 1.00, "output": 5.00},     # Claude Haiku 4.5
    }

    def record(self, request_id: str, model: str, prompt_tokens: int, completion_tokens: int, **kwargs) -> float:
        rates = self.PRICING.get(model, {"input": 5.00, "output": 15.00})
        cost = (prompt_tokens * rates["input"] + completion_tokens * rates["output"]) / 1_000_000
        record = CostRecord(
            request_id=request_id,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost,
            **kwargs,
        )
        self._records.append(record)
        return cost

    def cost_per_session(self) -> dict[str, float]:
        by_session = defaultdict(float)
        for r in self._records:
            by_session[r.session_id or "no_session"] += r.cost_usd
        return dict(by_session)

    def report(self, slo_cost_per_conversation: float = 0.05) -> dict:
        total_cost = sum(r.cost_usd for r in self._records)
        session_costs = self.cost_per_session()
        avg_session_cost = sum(session_costs.values()) / max(len(session_costs), 1)

        return {
            "total_cost_usd": round(total_cost, 4),
            "n_requests": len(self._records),
            "avg_cost_per_request": round(total_cost / max(len(self._records), 1), 6),
            "avg_cost_per_session": round(avg_session_cost, 4),
            "sessions_over_slo": sum(
                1 for cost in session_costs.values() if cost > slo_cost_per_conversation
            ),
            "cost_slo_met": avg_session_cost <= slo_cost_per_conversation,
        }
```

### Load Testing with asyncio

```python
# tests/performance/test_concurrent_load.py
import asyncio
import time
import pytest
from src.clients.async_agent_client import AsyncAgentClient
from src.performance.latency_collector import LatencyCollector

async def run_concurrent_requests(
    client: AsyncAgentClient,
    queries: list[str],
    concurrency: int = 10,
) -> list[dict]:
    semaphore = asyncio.Semaphore(concurrency)
    results = []

    async def single_request(query: str, idx: int) -> dict:
        async with semaphore:
            start = time.perf_counter()
            output = await client.chat(query)
            elapsed = (time.perf_counter() - start) * 1000
            return {"idx": idx, "query": query, "output": output, "latency_ms": elapsed}

    tasks = [single_request(q, i) for i, q in enumerate(queries)]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    return [r for r in results if isinstance(r, dict)]

@pytest.mark.asyncio
async def test_concurrent_load_latency_slo(async_agent_client, load_test_queries):
    """p95 latency must stay below SLO under 20 concurrent users."""
    results = await run_concurrent_requests(
        async_agent_client,
        load_test_queries,
        concurrency=20,
    )
    latencies = sorted(r["latency_ms"] for r in results)
    n = len(latencies)
    p95 = latencies[int(n * 0.95)]
    p99 = latencies[int(n * 0.99)]

    assert p95 < 5000, f"p95 latency {p95:.0f}ms exceeds 5000ms SLO under 20 concurrent users"
    assert p99 < 12000, f"p99 latency {p99:.0f}ms exceeds 12000ms SLO"
```

### Quality Under Load

The most important AI-specific performance test: does quality degrade when the system is under load?

```python
# tests/performance/test_quality_under_load.py
import asyncio
import pytest
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

async def measure_quality_under_load(
    async_agent_client,
    golden_cases: list[dict],
    concurrency: int,
) -> dict:
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    semaphore = asyncio.Semaphore(concurrency)

    async def evaluate_case(case: dict) -> dict:
        async with semaphore:
            output = await async_agent_client.chat(case["input"], context=case.get("context"))
            embs = embed_model.encode([output, case["expected_behavior"]])
            score = float(cosine_similarity([embs[0]], [embs[1]])[0][0])
            return {"case_id": case["id"], "score": score}

    tasks = [evaluate_case(c) for c in golden_cases]
    results = await asyncio.gather(*tasks)
    scores = [r["score"] for r in results]
    return {
        "mean_score": sum(scores) / len(scores),
        "min_score": min(scores),
        "cases_below_threshold": sum(1 for s in scores if s < 0.78),
    }

@pytest.mark.asyncio
async def test_quality_stable_under_20_concurrent_users(async_agent_client, golden_cases):
    """Quality metrics must not degrade significantly under concurrent load."""
    # Baseline: sequential
    baseline = await measure_quality_under_load(async_agent_client, golden_cases[:20], concurrency=1)
    # Under load: 20 concurrent
    under_load = await measure_quality_under_load(async_agent_client, golden_cases[:20], concurrency=20)

    degradation = baseline["mean_score"] - under_load["mean_score"]
    assert degradation < 0.05, (
        f"Quality degraded under load: baseline={baseline['mean_score']:.3f}, "
        f"under load={under_load['mean_score']:.3f}, degradation={degradation:.3f}"
    )
```

### Rate Limit and Degraded Mode Testing

```python
# tests/performance/test_degraded_modes.py
import pytest
from unittest.mock import patch
from openai import RateLimitError

def test_rate_limit_handling(agent):
    """When rate limited, agent must retry with backoff and eventually respond or degrade gracefully."""
    call_count = 0

    def rate_limit_then_succeed(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count < 3:  # First 2 calls: rate limit
            raise RateLimitError("Rate limit exceeded", response=None, body=None)
        return mock_valid_response()  # Third call: success

    # Patch the create method on the completions resource (openai >= 1.0 client)
    with patch("openai.resources.chat.completions.Completions.create", side_effect=rate_limit_then_succeed):
        output = agent.chat("How many PT visits do I have?")

    assert output is not None
    assert len(output) > 10, "Agent returned empty output after rate limit recovery"
    assert call_count == 3, f"Expected 3 calls (2 rate limits + 1 success), got {call_count}"

def test_provider_outage_fallback(agent):
    """When provider is completely unavailable, agent must return a graceful degraded message."""
    with patch("openai.resources.chat.completions.Completions.create", side_effect=Exception("Service unavailable")):
        output = agent.chat("How many PT visits do I have?")

    assert output is not None
    # Graceful degradation: explain the issue without leaking technical details
    graceful_terms = ["unavailable", "try again", "later", "currently unable"]
    assert any(term in output.lower() for term in graceful_terms), (
        f"Agent did not produce graceful degraded response: {output}"
    )
```

---

## Common Pitfalls

### Pitfall 1: Measuring Only Mean Latency
Mean latency is misleading for heavy-tailed AI latency distributions. A mean of 2 seconds could represent a p99 of 5 seconds (acceptable) or 30 seconds (unacceptable). Always measure percentiles.

### Pitfall 2: Load Testing With Only Simple Queries
Short, simple queries are fast. A load test with only "yes/no" queries will produce unrealistically good latency numbers. Use a realistic mix: 60% simple, 30% multi-tool, 10% long-form generation.

### Pitfall 3: Not Testing Quality Under Load
A system that responds in 2 seconds under load but produces incoherent answers has failed the load test. Quality metrics must be part of the load test.

### Pitfall 4: Not Accounting for Concurrency in Cost Projections
Cost scales linearly with usage in theory. In practice, rate limit retries and context-rebuilding overhead can make cost superlinear under high concurrency. Always measure actual cost under load, not just projected from average cost-per-request.

### Pitfall 5: Not Testing Session Isolation Under Concurrency
Under concurrent load, race conditions in session state management can cause cross-user data leakage. This is both a performance concern and a P0 safety concern.

---

## References

- "Locust documentation" — https://docs.locust.io/
- "AsyncIO in Python" — https://docs.python.org/3/library/asyncio.html
- tiktoken (OpenAI token counting) — https://github.com/openai/tiktoken
- LiteLLM cost tracking — https://docs.litellm.ai/docs/completion/token_usage
- "Understanding percentile latency" — https://engineering.linkedin.com/performance/who-moved-my-99th-percentile-latency
