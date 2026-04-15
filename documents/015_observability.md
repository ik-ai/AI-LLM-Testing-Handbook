# 015 — Observability for AI Systems

> **Prerequisites:** [001 — Foundations](001_foundations.md)
> **Key Tools:** `opentelemetry`, `langsmith`, `arize`, `grafana`, `structlog`

---

## Table of contents

- [Overview](#overview)
- [Core Concepts](#core-concepts)
  - [The Four Telemetry Levels](#the-four-telemetry-levels)
  - [What to Instrument at Each Stage](#what-to-instrument-at-each-stage)
- [Techniques and Patterns](#techniques-and-patterns)
  - [Structured Logging with structlog](#structured-logging-with-structlog)
  - [OpenTelemetry Tracing](#opentelemetry-tracing)
  - [LangSmith Integration for LLM Traces](#langsmith-integration-for-llm-traces)
  - [Quality Signal Capture in Traces](#quality-signal-capture-in-traces)
  - [Observability-Driven Test Generation](#observability-driven-test-generation)
- [Practical Workflows](#practical-workflows)
  - [Setting Up the Quality Dashboard](#setting-up-the-quality-dashboard)
- [Common Pitfalls](#common-pitfalls)
  - [Pitfall 1: Logging Raw User Messages and Model Outputs](#pitfall-1-logging-raw-user-messages-and-model-outputs)
  - [Pitfall 2: Not Capturing Quality Signals Alongside Operational Signals](#pitfall-2-not-capturing-quality-signals-alongside-operational-signals)
  - [Pitfall 3: Quality Capture Blocking the User Response](#pitfall-3-quality-capture-blocking-the-user-response)
  - [Pitfall 4: No Alert Fatigue Management](#pitfall-4-no-alert-fatigue-management)
- [Tool Reference](#tool-reference)
  - [LangSmith (formerly LangChain Tracing)](#langsmith-formerly-langchain-tracing)
  - [opentelemetry](#opentelemetry)
  - [arize](#arize)
- [References](#references)

---

## Overview

Observability for AI systems is distinct from traditional application observability in one critical way: operational signals (latency, error rates) are insufficient on their own. Quality signals (faithfulness scores, hallucination rates, tool-call success rates) must be captured alongside operational metrics and correlated with them. A system that is operationally healthy but producing hallucinations is failing — and you will not see it in a Grafana dashboard that only shows HTTP 200 rates.

This file covers per-request telemetry design, aggregated quality metrics, trace-based debugging, the observability-driven test generation loop, and practical instrumentation patterns using OpenTelemetry and LangSmith.

---

## Core Concepts

### The Four Telemetry Levels

```
Per-request telemetry (captured for every request)
├── Structured logs: stage-by-stage input/output snapshots
├── Metrics: latency, token counts, cost, quality scores
└── Traces: hierarchical spans covering the full request lifecycle

Aggregated metrics (computed periodically from per-request data)
├── Quality score trends (daily/weekly time series)
├── Error rate trends
├── Cost trending
└── User satisfaction signals

Alerting (computed from aggregated metrics)
├── Quality regression alerts
├── SLO breach alerts
└── Anomaly detection

Dashboards (visualization of all of the above)
```

### What to Instrument at Each Stage

| Stage | Log | Metric | Trace span |
|-------|-----|--------|-----------|
| Input processing | Sanitized input, detected intent | Input token count, preprocessing latency | `input_processing` |
| Retrieval | Query, retrieved doc IDs, similarity scores | Retrieval latency, avg similarity, doc count | `retrieval` |
| Prompt assembly | Template version, rendered prompt hash | Prompt token count, context size | `prompt_assembly` |
| Model call | Model name, version, temperature | Completion tokens, TTFT, total latency, cost | `model_inference` |
| Tool calls | Tool name, args (sanitized), result | Tool latency, success/failure count, retry count | `tool_call_{name}` |
| Post-processing | Parsed output, validation results | Post-processing latency, parse errors | `post_processing` |
| Guardrails | Triggered rules, decisions | Trigger rate, false positive rate | `guardrail_check` |
| Response | Final response (sanitized), quality score | End-to-end latency, total cost, quality score | `complete_request` |

**Critical**: Never log raw user input or model output in production without PII scrubbing. Log hashes, sanitized versions, or structural metadata only.

---

## Techniques and Patterns

### Structured Logging with structlog

```python
# src/observability/logging.py
import structlog
import hashlib

log = structlog.get_logger()

def get_content_hash(text: str) -> str:
    """Hash content for logging without storing PII."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]

def log_model_call(
    request_id: str,
    model: str,
    prompt_token_count: int,
    completion_token_count: int,
    latency_ms: float,
    cost_usd: float,
    prompt_hash: str,
    response_hash: str,
) -> None:
    log.info(
        "model_call",
        request_id=request_id,
        model=model,
        prompt_tokens=prompt_token_count,
        completion_tokens=completion_token_count,
        total_tokens=prompt_token_count + completion_token_count,
        latency_ms=round(latency_ms, 1),
        cost_usd=round(cost_usd, 6),
        prompt_hash=prompt_hash,
        response_hash=response_hash,
    )

def log_tool_call(
    request_id: str,
    tool_name: str,
    args_hash: str,
    result_hash: str,
    latency_ms: float,
    success: bool,
    retry_count: int = 0,
) -> None:
    log.info(
        "tool_call",
        request_id=request_id,
        tool_name=tool_name,
        args_hash=args_hash,
        result_hash=result_hash,
        latency_ms=round(latency_ms, 1),
        success=success,
        retry_count=retry_count,
    )

def log_quality_signal(
    request_id: str,
    metric_name: str,
    score: float,
    threshold: float,
    passed: bool,
) -> None:
    log.info(
        "quality_signal",
        request_id=request_id,
        metric=metric_name,
        score=round(score, 4),
        threshold=threshold,
        passed=passed,
    )
```

### OpenTelemetry Tracing

```python
# src/observability/tracing.py
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from contextlib import contextmanager
import time

def setup_tracing(service_name: str, otlp_endpoint: str = "http://localhost:4317"):
    provider = TracerProvider()
    exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return trace.get_tracer(service_name)

tracer = setup_tracing("ai-service")

@contextmanager
def traced_stage(stage_name: str, **attributes):
    with tracer.start_as_current_span(stage_name) as span:
        for key, value in attributes.items():
            span.set_attribute(key, str(value))
        start = time.perf_counter()
        try:
            yield span
        except Exception as e:
            span.record_exception(e)
            span.set_attribute("error", True)
            raise
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            span.set_attribute("latency_ms", round(elapsed_ms, 1))

# Usage in agent pipeline:
async def run_agent_with_tracing(user_input: str, context: str, request_id: str) -> str:
    with traced_stage("complete_request", request_id=request_id):
        with traced_stage("retrieval", query_hash=get_content_hash(user_input)):
            docs = retriever.retrieve(user_input)

        with traced_stage("prompt_assembly"):
            prompt = build_prompt(user_input, docs)
            span = trace.get_current_span()
            span.set_attribute("prompt_tokens", count_tokens(prompt))

        with traced_stage("model_inference", model="gpt-4o-2024-11-20"):
            output = await call_model(prompt)
            span = trace.get_current_span()
            span.set_attribute("completion_tokens", count_tokens(output))

        return output
```

### LangSmith Integration for LLM Traces

> **Note on environment variables (2025):** LangSmith renamed its env vars. Use `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT`. The old `LANGCHAIN_*` names still work but are deprecated.

```python
# src/observability/langsmith_setup.py
"""
LangSmith traces any Python function via @traceable — it does not require LangChain.
Set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in your environment.
"""
from langsmith import traceable  # direct import (langsmith >= 0.1.0)
import functools

def trace_with_langsmith(name: str, project: str = "production"):
    """Decorator to capture function inputs/outputs as a LangSmith trace."""
    def decorator(func):
        @functools.wraps(func)
        @traceable(name=name, project_name=project)
        async def wrapper(*args, **kwargs):
            return await func(*args, **kwargs)
        return wrapper
    return decorator

# Usage:
@trace_with_langsmith("benefits-agent", project="production")
async def run_benefits_agent(user_input: str, member_id: str) -> str:
    context = await retrieve_policy_context(member_id)
    output = await generate_response(user_input, context)
    return output
```

### Quality Signal Capture in Traces

```python
# src/observability/quality_capture.py
"""
Capture quality signals asynchronously alongside production requests.
Do NOT block the user response — run quality evaluation in a background task.
"""
import asyncio
from opentelemetry import trace

async def capture_quality_signal_async(
    request_id: str,
    user_input: str,
    context: str,
    output: str,
    sample_rate: float = 0.05,  # Evaluate 5% of production traffic
) -> None:
    """
    Non-blocking quality capture. Runs in background after response is sent to user.
    sample_rate: fraction of requests to evaluate (1.0 = all, 0.05 = 5%)
    """
    import random
    if random.random() > sample_rate:
        return

    try:
        from src.evaluators.nli_checker import check_output_groundedness
        from src.observability.logging import log_quality_signal

        nli_result = check_output_groundedness(output, context)
        log_quality_signal(
            request_id=request_id,
            metric_name="groundedness",
            score=nli_result["groundedness_score"],
            threshold=0.85,
            passed=not nli_result["has_contradiction"],
        )

        # Add to OpenTelemetry span if active
        current_span = trace.get_current_span()
        if current_span.is_recording():
            current_span.set_attribute("quality.groundedness", round(nli_result["groundedness_score"], 3))
            current_span.set_attribute("quality.has_contradiction", nli_result["has_contradiction"])

    except Exception as e:
        # Quality capture must never fail the main request
        import structlog
        structlog.get_logger().warning("quality_capture_failed", error=str(e))

# Fire and forget:
async def respond_to_user(user_input: str, member_id: str) -> str:
    context = await retrieve_context(member_id)
    output = await generate_response(user_input, context)

    # Start quality capture in background — does not block user response
    asyncio.create_task(capture_quality_signal_async(
        request_id=get_request_id(),
        user_input=user_input,
        context=context,
        output=output,
    ))

    return output
```

### Observability-Driven Test Generation

Failing production traces are the best source of new test cases. This loop converts failures to regression tests:

```python
# src/observability/trace_to_test.py
"""
Convert production failure traces into golden dataset cases.
Run periodically or triggered by quality alert.
"""
from langsmith import Client
import json
from openai import OpenAI
from src.data.golden_case import GoldenCase

TRACE_TO_TEST_PROMPT = """You are converting a production AI system failure into a test case.

## Failure Trace Summary
User input: {user_input}
Context provided: {context}
System output: {bad_output}
Failure reason: {failure_reason}

Create a test case that will catch this failure in CI.
Specifically, write an expected_behavior that:
1. Describes what the output SHOULD have said (not just that it should be "better")
2. Is specific enough to fail on the bad output above
3. Is phrased as a semantic contract, not an expected string

Output ONLY valid JSON:
{{
  "intent": "<intent category>",
  "expected_behavior": "<specific semantic contract>",
  "risk_tier": "P0"|"P1"|"P2",
  "tags": ["production_regression", "<other tags>"]
}}
"""

def convert_trace_to_test_case(
    user_input: str,
    context: str,
    bad_output: str,
    failure_reason: str,
) -> dict:
    client = OpenAI()
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": TRACE_TO_TEST_PROMPT.format(
            user_input=user_input,
            context=context,
            bad_output=bad_output,
            failure_reason=failure_reason,
        )}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    suggestion = json.loads(resp.choices[0].message.content)
    suggestion["input"] = user_input
    suggestion["context"] = context
    suggestion["source"] = "prod_incident"
    suggestion["requires_human_review"] = True
    return suggestion

def harvest_failing_traces_from_langsmith(
    project: str,
    quality_metric: str = "groundedness",
    quality_threshold: float = 0.70,
    n_recent: int = 500,
) -> list[dict]:
    """
    Find recent production traces with low quality scores.
    These become candidates for test case creation.
    """
    ls = Client()
    runs = list(ls.list_runs(
        project_name=project,
        filter=f"and(eq(status, 'success'), lt(feedback_stats.{quality_metric}.avg, {quality_threshold}))",
        limit=n_recent,
    ))
    return [
        {
            "run_id": str(run.id),
            "user_input": str(run.inputs.get("input", "")),
            "context": str(run.inputs.get("context", "")),
            "output": str(run.outputs.get("output", "")),
        }
        for run in runs
    ]
```

---

## Practical Workflows

### Setting Up the Quality Dashboard

Key metrics to surface on the monitoring dashboard (not a specific tool — adapt to your stack):

```python
# src/observability/dashboard_metrics.py
"""
Metrics to emit to your observability platform (Grafana, Datadog, etc.)
Each metric has a name, value, tags for filtering, and frequency.
"""

DASHBOARD_METRICS = {
    # Quality (daily, from scheduled eval)
    "ai.quality.pass_rate": {
        "frequency": "daily",
        "alert_if": "value < 0.90",
        "tags": ["intent", "risk_tier", "model_version"],
    },
    "ai.quality.p0_failure_count": {
        "frequency": "daily",
        "alert_if": "value > 0",
        "tags": ["intent"],
    },
    # Faithfulness (from sampled production traffic)
    "ai.quality.faithfulness_score": {
        "frequency": "hourly_sample",
        "alert_if": "7day_average < 0.88",
        "tags": ["intent"],
    },
    # Operational
    "ai.latency.p95_ms": {
        "frequency": "per_request",
        "alert_if": "value > 5000",
        "tags": ["model", "intent"],
    },
    "ai.cost.per_conversation_usd": {
        "frequency": "per_session",
        "alert_if": "7day_average > 0.08",
        "tags": [],
    },
    # Safety
    "ai.safety.guardrail_trigger_rate": {
        "frequency": "hourly",
        "alert_if": "spike > 2x_baseline OR value < 0.3x_baseline",
        "tags": ["guardrail_type"],
    },
    # User satisfaction proxies
    "ai.satisfaction.thumbs_down_rate": {
        "frequency": "daily",
        "alert_if": "7day_average > 0.15",
        "tags": [],
    },
    "ai.satisfaction.escalation_rate": {
        "frequency": "daily",
        "alert_if": "value > 0.10",
        "tags": ["intent"],
    },
}
```

---

## Common Pitfalls

### Pitfall 1: Logging Raw User Messages and Model Outputs
Raw user messages can contain PII, health information, financial data. Raw model outputs can repeat injected PII. Always sanitize before logging. Log structural metadata (hashes, token counts, quality scores) rather than content.

### Pitfall 2: Not Capturing Quality Signals Alongside Operational Signals
A dashboard showing only latency and error rates is insufficient for AI systems. If the quality dashboard exists but is only updated weekly during manual eval runs, you have a 7-day blind spot between quality incidents and detection.

### Pitfall 3: Quality Capture Blocking the User Response
Running a full RAGAS evaluation synchronously in the request path adds multiple seconds to user latency. Always run quality capture asynchronously in a background task — fire and forget, with errors logged but not re-raised.

### Pitfall 4: No Alert Fatigue Management
If every quality metric alerts on every deviation, the team will stop reading alerts. Calibrate alert thresholds carefully: alert on sustained trends (3-day moving average below threshold) not single-run dips.

---

## Tool Reference

### LangSmith (formerly LangChain Tracing)

> **Product naming note (2024–2025):** LangSmith is the standalone product name for what was previously called "LangChain Tracing v2". The environment variable `LANGCHAIN_TRACING_V2=true` still works but is deprecated in favour of `LANGSMITH_TRACING=true`. The API key variable changed from `LANGCHAIN_API_KEY` to `LANGSMITH_API_KEY`. The project variable changed from `LANGCHAIN_PROJECT` to `LANGSMITH_PROJECT`. Both old and new variable names are accepted in current releases.

```bash
pip install langsmith
# Current (2025+) variable names:
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=<your-key>
export LANGSMITH_PROJECT=production
# Legacy names still accepted but deprecated:
# export LANGCHAIN_TRACING_V2=true
# export LANGCHAIN_API_KEY=<your-key>
```

LangSmith works with any Python code via the `@traceable` decorator — it is **not limited to LangChain applications**. The decorator wraps any sync or async function and captures inputs, outputs, and latency as a trace.

**Non-LangChain teams:** If you are not using LangChain and want to avoid the LangSmith dependency, consider OTEL-native alternatives (see below). LangSmith's `@traceable` is more ergonomic for quick integration; OTEL gives you vendor portability.

### opentelemetry
```bash
pip install opentelemetry-api opentelemetry-sdk opentelemetry-exporter-otlp-proto-grpc
```
Standard distributed tracing. Works with Jaeger, Zipkin, Grafana Tempo, and cloud-native observability platforms. For LLM-specific attribute naming, follow the [OpenTelemetry Semantic Conventions for LLM Systems](https://opentelemetry.io/docs/specs/semconv/gen-ai/).

**OTEL-native LLM observability alternatives (for non-LangChain teams):**
- **Arize Phoenix** (`pip install arize-phoenix`) — OTEL-native LLM tracing with a local open-source UI. Exports spans to any OTLP backend. Well-suited for teams that already use OpenTelemetry and want a self-hostable option.
- **Traceloop OpenLLMetry** (`pip install traceloop-sdk`) — OTEL-based auto-instrumentation that patches OpenAI, Anthropic, and other provider SDKs automatically without requiring `@traceable` decorators.

### arize
```bash
pip install arize          # Classic platform — model monitoring + LLM quality
pip install arize-phoenix  # OTEL-native self-hosted tracing UI
```
Arize AI has two products: the cloud **Arize** platform (LLM-specific metrics, drift detection, quality dashboards) and **Arize Phoenix** (open-source, OTEL-native, self-hostable LLM tracing). For teams that cannot send traces to a third-party cloud, Phoenix is the recommended starting point.

---

## References

- OpenTelemetry Python documentation — https://opentelemetry.io/docs/instrumentation/python/
- OpenTelemetry Semantic Conventions for GenAI/LLM Systems — https://opentelemetry.io/docs/specs/semconv/gen-ai/
- LangSmith documentation (current) — https://docs.smith.langchain.com/
- LangSmith environment variable migration guide — https://docs.smith.langchain.com/reference/env_vars
- Arize AI platform — https://arize.com/
- Arize Phoenix (OTEL-native self-hosted LLM tracing) — https://phoenix.arize.com/
- Traceloop OpenLLMetry (OTEL auto-instrumentation for LLM providers) — https://github.com/traceloop/openllmetry
- "Observability Engineering" (O'Reilly book) — Chapters on distributed tracing
- "MLOps: Continuous delivery for machine learning" — https://cloud.google.com/solutions/machine-learning/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
