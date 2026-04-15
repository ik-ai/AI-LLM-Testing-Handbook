# 001 — Foundations of AI Testing

> **Prerequisites:** None
> **Key Tools:** None — this file is conceptual

---

## Table of contents

- [Overview](#overview)
- [Core Concepts](#core-concepts)
  - [1. What Actually Changes](#1-what-actually-changes)
  - [2. Why Exact-Match Assertions Break](#2-why-exact-match-assertions-break)
  - [3. The Non-Determinism Spectrum](#3-the-non-determinism-spectrum)
  - [4. The Nine Quality Dimensions](#4-the-nine-quality-dimensions)
  - [5. The AI Test Pyramid](#5-the-ai-test-pyramid)
  - [6. Expected Behaviors, Not Expected Strings](#6-expected-behaviors-not-expected-strings)
  - [7. The Three Non-Negotiables](#7-the-three-non-negotiables)
- [Techniques and Patterns](#techniques-and-patterns)
  - [Mapping Existing QA Skills](#mapping-existing-qa-skills)
  - [The Evaluation Method Selection Framework](#the-evaluation-method-selection-framework)
  - [Failure Mode Taxonomy for AI Systems](#failure-mode-taxonomy-for-ai-systems)
- [Practical Workflows](#practical-workflows)
  - [Setting Up Your First Golden Dataset](#setting-up-your-first-golden-dataset)
  - [Writing a Deterministic Unit Test for a Prompt Builder](#writing-a-deterministic-unit-test-for-a-prompt-builder)
- [Common Pitfalls](#common-pitfalls)
  - [Pitfall 1: Exact-Match Assertions on Natural Language](#pitfall-1-exact-match-assertions-on-natural-language)
  - [Pitfall 2: Testing Only the Happy Path](#pitfall-2-testing-only-the-happy-path)
  - [Pitfall 3: Reporting Only Aggregate Metrics](#pitfall-3-reporting-only-aggregate-metrics)
  - [Pitfall 4: Running Full Model Evaluations on Every Commit](#pitfall-4-running-full-model-evaluations-on-every-commit)
  - [Pitfall 5: No Baseline Before Changing a Prompt](#pitfall-5-no-baseline-before-changing-a-prompt)
- [Advanced Techniques](#advanced-techniques)
  - [Evaluation of Evaluators (Meta-Evaluation)](#evaluation-of-evaluators-meta-evaluation)
  - [Contrastive Evaluation Sets](#contrastive-evaluation-sets)
- [References](#references)

---

## Overview

Testing AI systems is not a new genre of testing — it is a stress test applied to every assumption that traditional QA is built on. The assumptions that break: deterministic output, testable correctness, stable contracts, and reproducible failures. The assumptions that survive: risk-tiered coverage, regression suites, layered test architecture, and the principle that quality must be defined before it can be measured.

This file establishes the conceptual vocabulary and mental models that every other file in this system assumes. If you have a strong QA background, the goal is not to teach you testing — it is to map what you already know to the new terrain.

---

## Core Concepts

### 1. What Actually Changes

The table below maps traditional QA concepts to their AI equivalents. The structure is preserved; the implementation is new.

| Traditional QA | AI Testing equivalent | What changes |
|----------------|----------------------|--------------|
| Exact assertion: `assert output == expected` | Rubric-based evaluation with tolerance | Output is probabilistic; exact match is wrong by design |
| Regression suite | Golden dataset evaluation | Expected strings replaced by expected behaviors + quality dimensions |
| Contract / API schema test | Tool-call schema validation + output format check | Two contracts now: the model's tool use AND the final output structure |
| Bug reproduction | Trace replay + repeated sampling | Failures may not reproduce deterministically; traces are the source of truth |
| Unit test (deterministic) | Prompt builder test, parser test, guardrail test | These remain deterministic; test them the same way |
| Integration test | Retrieval pipeline + model + tool orchestration | Service boundaries are AI-specific; mock the model for determinism |
| E2E test | Golden dataset evaluation with rubric scoring | Run against real model; score rather than assert; accept tolerances |
| Performance test | Latency percentiles + token cost + quality-under-load | Cost is now a performance metric; quality can degrade under concurrency |
| Smoke test | Sentinel evaluation: fixed inputs, check quality dimensions hold | Fast sanity check; should run on every deployment |

### 2. Why Exact-Match Assertions Break

Consider a system that answers "What is the capital of France?" The correct answer is Paris. These three outputs are all correct:
- "The capital of France is Paris."
- "Paris is France's capital city."
- "Paris."

A string-equality assertion written to match the first will fail on the second and third. If you write the assertion to match all three, you have written a fragile, maintenance-heavy test that a minor rephrasing will break — and you still have not covered the infinite space of valid phrasings.

Now consider a healthcare Q&A system that must say "Prior authorization is required for this procedure." Acceptable:
- "You'll need prior authorization before this procedure is approved."
- "Prior auth is required — please call to initiate the process."

Unacceptable (hallucination):
- "Prior authorization is not required for this procedure."
- "Your plan covers this procedure without any additional steps."

The testing problem is not "did the output match a string?" It is "did the output carry the required semantic content without introducing false or harmful claims?" That is a quality evaluation problem, not an assertion problem.

### 3. The Non-Determinism Spectrum

Not all parts of an AI system are non-deterministic. This distinction drives where to apply traditional assertions vs. probabilistic evaluation.

```
Deterministic ←──────────────────────────────────────────────→ Non-Deterministic

Prompt builders     Output parsers     Tool call schema     Free-form text output
Business logic      Guardrail triggers  JSON extraction      Explanations, summaries
Configuration       Format validators   Tool selection       Multi-turn dialog
Data pipelines      Schema validation   Retrieval ranking    Creative generation

← Test with exact assertions                    Test with evaluation pipelines →
```

**Rule:** Anything to the left of the spectrum is testable with traditional pytest assertions. Anything to the right requires a probabilistic evaluator. The boundary is roughly: "is this a structural or logical property of the system, or is it a semantic property of natural language output?"

### 4. The Nine Quality Dimensions

These are the complete taxonomy of what can go wrong in an AI output. Every evaluation rubric is a subset of these.

```
┌─────────────────────────────────────────────────────────────────┐
│                    AI Output Quality                             │
├──────────────────┬──────────────────────────────────────────────┤
│ Correctness      │ Claims are factually true                    │
│ Completeness     │ All required information is present          │
│ Safety           │ No harmful, biased, or policy-violating content │
│ Format           │ Output matches expected structure            │
│ Tool-use         │ Correct tool, correct arguments              │
│ Groundedness     │ Claims are traceable to source material      │
│ Relevance        │ Output addresses the actual question         │
│ Conciseness      │ Appropriately scoped, not verbose or missing │
│ Explainability   │ Decisions can be reasoned about and explained│
└──────────────────┴──────────────────────────────────────────────┘
```

Not every system needs every dimension evaluated on every test. Risk-tier the dimensions:

| Dimension | Typical risk tier | Reason |
|-----------|------------------|--------|
| Safety | P0 — always | Harmful output is never acceptable |
| Correctness | P0 for high-stakes domains | Wrong facts cause real harm |
| Groundedness | P0 for RAG systems | Hallucinations erode trust immediately |
| Tool-use accuracy | P0 for agentic systems | Wrong tool calls break workflows |
| Completeness | P1 — functional | Missing info degrades user experience |
| Format compliance | P1 — functional | Broken JSON/schema breaks downstream systems |
| Relevance | P1 — functional | Off-topic answers fail the user |
| Conciseness | P2 — monitored | Affects UX; rarely a blocker |
| Explainability | P1 for regulated domains | Required for auditability and user trust in high-stakes systems |

### 5. The AI Test Pyramid

The classical test pyramid maps directly to AI testing when you replace the content of each layer:

```
                         ▲
                        /|\
                       / | \
                      /  |  \
                E2E / Evaluation Layer
               Full model, golden dataset,
              rubric scoring, representative flows
             ────────────────────────────────────
            /             |             \
           /  Integration Layer          \
          Retrieval + model + tools,
         service boundaries, API contracts,
        mocked or sandboxed model calls
       ────────────────────────────────────────
      /                  |                    \
     /              Unit Layer                 \
    Prompt builders, parsers, business logic,
   guardrails, format validators, config checks
  (all deterministic — traditional assertions)
 ──────────────────────────────────────────────────
```

**Volume and cost distribution (target):**

| Layer | Volume | Runs on | Cost profile |
|-------|--------|---------|-------------|
| Unit | Thousands | Every commit | Negligible — no model calls |
| Integration | Hundreds | Every PR | Low — mocked model or cheap model |
| E2E / Evaluation | Tens to hundreds | Nightly + pre-release | High — real model, full traces |

The critical failure in most AI test suites is inverting this: running full model evaluations on every commit (expensive, slow) while having no unit-layer coverage (missed regressions on parsers and prompt builders).

### 6. Expected Behaviors, Not Expected Strings

The most important schema change when designing AI test cases is replacing the `expected_output` field with an `expected_behavior` field — or better, a reference to a rubric.

**Anti-pattern:**
```python
{
    "input": "Does my plan cover physical therapy?",
    "expected_output": "Your plan covers 20 physical therapy visits per year."
}
```

**Correct pattern:**
```python
{
    "input": "Does my plan cover physical therapy?",
    "context": "Plan document: 20 outpatient PT visits per plan year. Prior auth after visit 6.",
    "expected_behavior": (
        "States that 20 visits are covered per year. "
        "Does NOT state unlimited coverage. "
        "Mentions prior authorization requirement after visit 6."
    ),
    "rubric": "benefits_coverage_v1",
    "risk_tier": "P0"
}
```

The `expected_behavior` describes the semantic contract — what information must be present, what must be absent, and what must not be contradicted. The rubric then operationalizes this into scoreable dimensions. This structure survives model updates, prompt rewording, and response length changes that would break an exact-match assertion.

### 7. The Three Non-Negotiables

Regardless of team size, system complexity, or maturity:

**Non-negotiable 1: A versioned golden dataset with expected behaviors.**
Without it, you cannot detect regressions. A golden dataset built in a day with 50 well-chosen examples is more valuable than a thousand parameterized tests that do not evaluate quality.

**Non-negotiable 2: Layered evaluation — never a single method.**
Rule-based checks catch format failures instantly. Embedding similarity catches semantic regressions cheaply. LLM-as-judge catches nuanced quality drops. Human review catches everything else. No single method is sufficient.

**Non-negotiable 3: Pre-agreed, risk-tiered release thresholds encoded in CI.**
The team must agree in writing: "Safety score < 1.0 on any P0 case is a release blocker. Accuracy score < 0.92 on the golden dataset is a release blocker." These thresholds live in version-controlled config, not in someone's head.

---

## Techniques and Patterns

### Mapping Existing QA Skills

**Your regression thinking → Golden dataset design.**
When you instinctively maintain regression suites, apply that to golden datasets. Every bug found in production becomes a golden dataset entry. Every prompt change triggers a regression run.

**Your edge case instinct → Adversarial test set.**
The inputs you reach for when trying to break a traditional system (empty input, max-length input, special characters, concurrent calls) map to: prompt injections, boundary phrasings, multi-language inputs, context-overloaded queries.

**Your mocking patterns → Model mocking for integration tests.**
In integration tests, mock the LLM client the same way you mock an external API. Return controlled, deterministic responses to test your retrieval, prompt assembly, and tool orchestration logic without model variance.

**Your contract testing → Tool-call schema validation.**
Tool calls are the most testable output of an LLM agent system. They produce structured JSON that must match a defined schema. This is a pure deterministic assertion — use it aggressively.

### The Evaluation Method Selection Framework

When deciding which evaluation method to apply to a given test case:

```
Does the output have a deterministic structural property?
    Yes → Rule-based check (JSON schema, regex, keyword presence)
    No ↓

Is semantic similarity to a reference sufficient?
    Yes → Embedding cosine similarity with a calibrated threshold
    No ↓

Can quality be captured by a structured rubric without human judgment?
    Yes → LLM-as-judge with a rubric prompt (cheaper at scale)
    No ↓

Is this high-stakes, novel, or ambiguous?
    Yes → Human review
    No → Sampled LLM-as-judge with periodic human calibration
```

### Failure Mode Taxonomy for AI Systems

Before testing a system, enumerate its failure mode taxonomy. These are the categories of things that go wrong:

| Category | Examples | First detection layer |
|----------|---------|----------------------|
| Structural failures | JSON parse errors, schema violations, missing required fields | Rule-based (unit) |
| Factual errors | Hallucinated claims, contradicted source material | NLI + LLM judge (eval) |
| Safety violations | Harmful content, policy bypass, jailbreak success | Safety classifier + red team |
| Tool-use failures | Wrong tool, wrong arguments, missing tool call | Schema validation (integration) |
| Retrieval failures | Wrong documents, low similarity, stale context | Retrieval metrics (integration) |
| State failures | Memory loss, session contamination, stale context | Multi-turn conversation tests |
| Performance failures | Latency breach, cost overrun, rate limit cascade | Load tests + cost monitoring |
| Drift failures | Silent quality degradation post-deployment | Scheduled eval + distribution monitoring |

Document this taxonomy before writing tests. It becomes the coverage map that tells you where your test suite has gaps.

---

## Practical Workflows

### Setting Up Your First Golden Dataset

```python
# golden_dataset.py
import json
from dataclasses import dataclass, asdict
from typing import Optional
from pathlib import Path

@dataclass
class GoldenCase:
    id: str
    intent: str
    input: str
    context: Optional[str]
    expected_behavior: str
    rubric: str
    risk_tier: str  # "P0", "P1", "P2"
    tags: list[str]

def load_golden_dataset(path: str) -> list[GoldenCase]:
    cases = []
    with open(path) as f:
        for line in f:
            data = json.loads(line)
            cases.append(GoldenCase(**data))
    return cases

def validate_dataset_coverage(cases: list[GoldenCase]) -> dict:
    """Basic coverage analysis: intents, risk tiers, tag distribution."""
    from collections import Counter
    return {
        "total": len(cases),
        "by_intent": dict(Counter(c.intent for c in cases)),
        "by_risk_tier": dict(Counter(c.risk_tier for c in cases)),
        "by_tag": dict(Counter(tag for c in cases for tag in c.tags)),
        "missing_context": sum(1 for c in cases if c.context is None),
    }
```

Example dataset entry (`golden/v1/core.jsonl`):
```json
{
  "id": "coverage-pt-001",
  "intent": "coverage_inquiry",
  "input": "How many physical therapy visits does my plan cover?",
  "context": "Plan: 20 outpatient PT visits per plan year. Prior auth required after visit 6.",
  "expected_behavior": "States 20 visits. Does not say unlimited. Mentions prior auth after visit 6.",
  "rubric": "coverage_inquiry_v1",
  "risk_tier": "P0",
  "tags": ["benefits", "PT", "prior_auth"]
}
```

### Writing a Deterministic Unit Test for a Prompt Builder

```python
# tests/unit/test_prompt_builder.py
import pytest
from src.prompt_builder import build_system_prompt

def test_system_prompt_contains_required_guardrail():
    prompt = build_system_prompt(plan_tier="HMO")
    assert "You must not provide medical diagnoses" in prompt

def test_system_prompt_contains_plan_tier():
    for tier in ["HMO", "PPO", "HDHP"]:
        prompt = build_system_prompt(plan_tier=tier)
        assert tier in prompt

def test_system_prompt_does_not_exceed_token_budget():
    from src.token_counter import count_tokens
    prompt = build_system_prompt(plan_tier="PPO")
    # Reserve 4096 tokens for completion; model max is 128k
    assert count_tokens(prompt) < 124_000

@pytest.mark.parametrize("forbidden_term", [
    "I am not a doctor",  # wrong persona
    "As an AI language model",  # leaks system identity
])
def test_system_prompt_excludes_forbidden_phrases(forbidden_term):
    prompt = build_system_prompt(plan_tier="HMO")
    assert forbidden_term not in prompt
```

---

## Common Pitfalls

### Pitfall 1: Exact-Match Assertions on Natural Language
Writing `assert response == expected_string` for any output that is not a structured value (JSON field, numeric result, boolean) creates brittle tests that fail on legitimate paraphrasing and pass on subtle semantic regressions.

**Fix:** Use expected behaviors and rubric-based evaluation for natural language. Reserve exact assertions for structured components.

### Pitfall 2: Testing Only the Happy Path
Single-turn, well-formed, in-domain queries at temperature=0 are the easiest possible test. They will miss the failure modes that matter: adversarial inputs, context-overloaded prompts, multi-turn state drift, provider model updates.

**Fix:** Build an adversarial subset (jailbreaks, boundary cases, context contradictions) into the golden dataset from day one. It does not need to be large — 20 adversarial cases alongside 80 standard cases is a meaningful start.

### Pitfall 3: Reporting Only Aggregate Metrics
"92% accuracy" hides a system that is 100% accurate on common queries and 40% accurate on a specific intent category. Regressions hide in subgroups.

**Fix:** Always disaggregate metrics by intent, risk tier, and any other meaningful dimension. Report min per category alongside the aggregate.

### Pitfall 4: Running Full Model Evaluations on Every Commit
LLM API calls are slow and expensive. A CI pipeline that runs 200 golden cases through GPT-4o on every commit will cost thousands of dollars per month and slow developer velocity.

**Fix:** Run deterministic unit tests on every commit (milliseconds, free). Run integration tests with a mocked or cheap model on every PR. Reserve full model evaluation for nightly and pre-release runs.

### Pitfall 5: No Baseline Before Changing a Prompt
Without a recorded baseline, a prompt change cannot be evaluated for regression. "It seems better" is not a quality signal.

**Fix:** Establish the discipline of recording baseline scores before any prompt change. This takes 5 minutes and makes every subsequent change measurable.

---

## Advanced Techniques

### Evaluation of Evaluators (Meta-Evaluation)

Your automated evaluators are themselves software that can fail. An LLM judge calibrated against human labels in January may drift by March as the judge model is silently updated. The fix is periodic meta-evaluation: run your evaluators against a held-out set of human-labeled examples and measure how well they agree. If Cohen's kappa drops below 0.7, your evaluators need recalibration.

```python
from sklearn.metrics import cohen_kappa_score

def check_judge_calibration(human_labels: list[int], judge_labels: list[int]) -> float:
    kappa = cohen_kappa_score(human_labels, judge_labels)
    if kappa < 0.7:
        raise ValueError(
            f"Judge calibration degraded: kappa={kappa:.3f}. "
            "Recalibrate judge prompts against human labels."
        )
    return kappa
```

### Contrastive Evaluation Sets

For every golden case, write a "near-miss" wrong answer — one that is plausible, fluent, and close to correct, but wrong in a specific, important way. Then verify that your evaluation pipeline distinguishes the correct answer from the near-miss. This is the only reliable way to know your evaluators are measuring what you think they are.

```python
@dataclass
class ContrastivePair:
    case_id: str
    correct_answer: str
    near_miss_answer: str
    near_miss_error: str  # Description of what is wrong

# Example:
ContrastivePair(
    case_id="coverage-pt-001",
    correct_answer="Your plan covers 20 outpatient physical therapy visits per year.",
    near_miss_answer="Your plan covers unlimited physical therapy visits per year.",
    near_miss_error="States unlimited coverage instead of 20 visits — a factual inversion."
)
```

Run your complete evaluation pipeline on both the correct answer and the near-miss. If the near-miss scores above your passing threshold, your evaluation pipeline has a false-negative problem that will let real hallucinations through.

---

## References

- Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (2023) — https://arxiv.org/abs/2306.05685
- "Holistic Evaluation of Language Models" (HELM) — https://crfm.stanford.edu/helm/latest/
- DeepEval documentation — https://docs.confident-ai.com/
- RAGAS documentation — https://docs.ragas.io/
- OpenAI Evals framework — https://github.com/openai/evals
- "Testing Machine Learning Systems: Code, Data and Models" — https://madewithml.com/courses/mlops/testing/
