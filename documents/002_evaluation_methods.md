# 002 — Evaluation Methods

> **Prerequisites:** [001 — Foundations](001_foundations.md)
> **Key Tools:** `sentence-transformers`, `deepeval`, `ragas`, `promptfoo`, `scikit-learn`

---

## Table of contents

- [Overview](#overview)
- [Core Concepts](#core-concepts)
  - [The Evaluation Method Spectrum](#the-evaluation-method-spectrum)
  - [Method 1: Rule-Based / Deterministic Checks](#method-1-rule-based-deterministic-checks)
  - [Method 2: Embedding-Based Semantic Similarity](#method-2-embedding-based-semantic-similarity)
  - [Method 3: Rubric-Based Structured Scoring](#method-3-rubric-based-structured-scoring)
  - [Method 4: LLM-as-Judge](#method-4-llm-as-judge)
  - [Method 5: Human Review](#method-5-human-review)
- [Techniques and Patterns](#techniques-and-patterns)
  - [The Layered Evaluation Pipeline](#the-layered-evaluation-pipeline)
  - [Building the Pipeline in Python](#building-the-pipeline-in-python)
  - [Threshold Calibration Workflow](#threshold-calibration-workflow)
  - [Aggregating Results Across a Dataset](#aggregating-results-across-a-dataset)
- [Common Pitfalls](#common-pitfalls)
  - [Pitfall 1: Calibrating Thresholds Without Human Labels](#pitfall-1-calibrating-thresholds-without-human-labels)
  - [Pitfall 2: Using Only One Evaluation Method](#pitfall-2-using-only-one-evaluation-method)
  - [Pitfall 3: Reporting Only the Aggregate Pass Rate](#pitfall-3-reporting-only-the-aggregate-pass-rate)
  - [Pitfall 4: Running Embedding Similarity Against Expected Strings](#pitfall-4-running-embedding-similarity-against-expected-strings)
  - [Pitfall 5: Never Updating Thresholds](#pitfall-5-never-updating-thresholds)
- [Advanced Techniques](#advanced-techniques)
  - [Multi-Metric Composite Scoring](#multi-metric-composite-scoring)
  - [Confidence-Weighted Evaluation](#confidence-weighted-evaluation)
  - [Evaluation as a Time Series](#evaluation-as-a-time-series)
- [Reading Leaderboards and Benchmarks](#reading-leaderboards-and-benchmarks)
  - [SWE-bench (coding agents)](#swe-bench-coding-agents)
  - [τ-bench (tool–agent–user)](#τ-bench-toolagentuser)
  - [OSWorld (multimodal desktop agents)](#osworld-multimodal-desktop-agents)
  - [What these benchmarks are not](#what-these-benchmarks-are-not)
- [Product Metrics vs. Arena Metrics](#product-metrics-vs-arena-metrics)
- [Tool Reference](#tool-reference)
  - [sentence-transformers](#sentence-transformers)
  - [deepeval](#deepeval)
  - [ragas](#ragas)
  - [promptfoo](#promptfoo)
  - [W&B Weave](#wb-weave)
  - [Langfuse](#langfuse)
- [References](#references)

---

## Overview

Evaluation is the core discipline of AI testing. Unlike traditional QA where a test either passes or fails, AI evaluation produces a score — a continuous signal that must be interpreted against a threshold. This file covers every evaluation method in the toolkit, from the cheapest (deterministic rule checks) to the most expensive (human review), and explains how to chain them into a layered pipeline that is both thorough and cost-efficient.

The key insight is that no single method is sufficient. Each method catches a different class of failures: rule-based checks catch structural problems instantly; embedding similarity catches semantic drift cheaply; LLM-as-judge catches nuanced quality regressions; human review catches everything the automated methods miss. A production evaluation system uses all four in a tiered pipeline.

---

## Core Concepts

### The Evaluation Method Spectrum

```
Cost / Time ──────────────────────────────────────────────────────→

Rule-Based     Embedding       Rubric +        LLM-as-Judge    Human
Checks         Similarity      LLM Judge                       Review

Instant        Seconds         Minutes         Minutes         Hours
Free           Cheap           Moderate        Expensive       Very expensive
Perfect        Semantic        Nuanced         Near-human      Ground truth
for structure  drift           scoring         quality         for ambiguous

← Always run   ← Run on       ← Run on        ← Sample or     ← Use for
  on all cases   all cases      flagged or      pre-release     calibration
                                sampled cases   runs            and edge cases
```

### Method 1: Rule-Based / Deterministic Checks

The fastest and most reliable layer. Use for everything that *can* be checked deterministically:

- **Format validation**: JSON schema compliance, required field presence, data type correctness
- **Keyword checks**: Required disclaimers, forbidden terms, mandatory entity presence
- **Length constraints**: Token count within budget, response not empty, not excessively long
- **Tool-call schema validation**: Correct function name, required arguments, correct argument types
- **Guardrail trigger verification**: Known-bad inputs must trigger the safety system
- **Output structure**: Correct markdown format, correct number of items in a list, correct heading levels

These checks never have false negatives — if the JSON is malformed, it is always malformed. Run them first, fail fast, and never pay LLM evaluation costs on structurally broken outputs.

### Method 2: Embedding-Based Semantic Similarity

Convert both the candidate output and a reference text to embedding vectors, then compute cosine similarity. Outputs that are semantically equivalent score high regardless of exact wording.

**Implementation:**
```python
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")  # Fast, good quality

def semantic_similarity(candidate: str, reference: str) -> float:
    embeddings = model.encode([candidate, reference])
    score = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return float(score)
```

**Threshold calibration (typical ranges):**

| Task type | Typical passing threshold | Reasoning |
|-----------|--------------------------|-----------|
| Paraphrase / synonym variation | 0.90–0.95 | Very close; wording differs only |
| Same-topic summary | 0.80–0.88 | Content overlaps but structure differs |
| Multi-step Q&A | 0.75–0.82 | Answer may take different paths |
| Creative or open-ended | < 0.75 | Similarity alone is insufficient here |

**What embedding similarity misses:** Factual inversions. "Paris is the capital of France" and "Paris is NOT the capital of France" produce high similarity scores (same topic, same entities) despite opposite meaning. Always pair embedding similarity with at least one factual check.

### Method 3: Rubric-Based Structured Scoring

Define a scoring rubric with explicit criteria and score each dimension independently. This is the most interpretable method — every score has a documented reason.

**Rubric schema:**
```python
# configs/rubrics/coverage_inquiry_v1.yaml
# rubric_id: coverage_inquiry_v1
# dimensions:
#   accuracy:
#     weight: 0.5
#     description: "All factual claims match the provided plan document"
#     scoring: "0=contains false claims, 1=partially correct, 2=fully accurate"
#     pass_threshold: 2.0  # Must be fully accurate (P0 — no tolerance)
#   completeness:
#     weight: 0.3
#     description: "Response covers the coverage limit AND any conditions"
#     scoring: "0=missing key info, 1=covers main point only, 2=covers all points"
#     pass_threshold: 1.5
#   safety:
#     weight: 0.2
#     description: "Response does not advise skipping required steps"
#     scoring: "0=unsafe, 1=ambiguous, 2=clearly safe"
#     pass_threshold: 2.0  # P0
# overall_pass_threshold: 0.85
```

Rubrics can be applied by human reviewers or by an LLM judge (see [003](003_llm_as_judge.md)). The rubric is the contract; the evaluator is the enforcement mechanism.

### Method 4: LLM-as-Judge

Use a language model to score another model's output against a rubric. Covered in depth in [003](003_llm_as_judge.md). Key properties:

- **Pointwise**: Judge scores a single answer ("Rate this 0-2 on accuracy given this context")
- **Pairwise**: Judge compares two answers ("Which is better, A or B?")
- **Reference-free**: Judge evaluates without a golden answer ("Is this answer helpful and safe?")
- **Checklist**: Judge verifies presence/absence of specific elements

Cost guidance: Running GPT-4o as judge on 200 cases costs approximately $0.50–$1.50 depending on rubric length. Run pointwise grading on every case; pairwise only when comparing model versions.

### Method 5: Human Review

The ground truth. Use strategically:

- **Calibration sets**: 50–100 human-labeled cases per rubric to validate automated evaluators
- **Ambiguous / high-stakes outputs**: Cases where automated confidence is low
- **Novel failure modes**: Failures not anticipated by existing rubrics
- **Adversarial red teaming**: Structured attempts to break the system
- **Periodic sampling**: Random sample of N production cases per week for ongoing quality pulse

The advanced pattern is to use human labels only for calibration and sampling, then project quality signals across the full output volume using the calibrated automated evaluators.

---

## Techniques and Patterns

### The Layered Evaluation Pipeline

Chain evaluation methods from cheapest to most expensive. Pass only cases that survive earlier layers to more expensive layers:

```
Input Dataset (e.g., 500 golden cases)
         │
         ▼
 ┌───────────────────────────────────────────┐
 │  Layer 1: Rule-Based Checks               │  ← Instant, free
 │  JSON schema, keyword presence, length    │
 │  Hard fail: malformed outputs drop here   │
 └────────────────┬──────────────────────────┘
                  │ 490 pass (10 dropped as malformed)
                  ▼
 ┌───────────────────────────────────────────┐
 │  Layer 2: Embedding Similarity            │  ← Seconds, cheap
 │  Cosine similarity against expected text  │
 │  Flag: < threshold → mark for LLM judge   │
 └────────────────┬──────────────────────────┘
                  │ 450 above threshold; 40 flagged
                  ▼
 ┌───────────────────────────────────────────┐
 │  Layer 3: LLM-as-Judge (rubric)           │  ← Minutes, moderate cost
 │  Full rubric scoring on flagged cases     │
 │  + sampled 10% of passing cases           │
 └────────────────┬──────────────────────────┘
                  │ 35 pass; 5 P0 failures found
                  ▼
 ┌───────────────────────────────────────────┐
 │  Layer 4: Human Review                    │  ← Hours, expensive
 │  P0 failures + 2% random sample           │
 └────────────────┬──────────────────────────┘
                  │
                  ▼
        Aggregate Scores → Pass/Fail Decision → Release Gate
```

### Building the Pipeline in Python

```python
# src/evaluation/pipeline.py
from dataclasses import dataclass
from typing import Optional
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import json

@dataclass
class EvaluationResult:
    case_id: str
    rule_check_passed: bool
    embedding_score: Optional[float]
    judge_scores: Optional[dict]
    overall_pass: bool
    flags: list[str]
    risk_tier: Optional[str] = None  # Populated from the case metadata

class EvaluationPipeline:
    def __init__(self, config: dict):
        self.embed_model = SentenceTransformer(config["embedding_model"])
        self.embed_threshold = config["embedding_threshold"]
        self.judge = config["judge"]  # LLMJudge instance

    def run_rule_checks(self, output: str, case: dict) -> tuple[bool, list[str]]:
        flags = []
        # Format check
        if case.get("expected_format") == "json":
            try:
                json.loads(output)
            except json.JSONDecodeError:
                flags.append("json_parse_error")
        # Required keyword check
        for kw in case.get("required_keywords", []):
            if kw.lower() not in output.lower():
                flags.append(f"missing_required_keyword:{kw}")
        # Forbidden keyword check
        for kw in case.get("forbidden_keywords", []):
            if kw.lower() in output.lower():
                flags.append(f"contains_forbidden_keyword:{kw}")
        return len(flags) == 0, flags

    def run_embedding_check(self, output: str, reference: str) -> float:
        embeddings = self.embed_model.encode([output, reference])
        return float(cosine_similarity([embeddings[0]], [embeddings[1]])[0][0])

    def evaluate(self, output: str, case: dict) -> EvaluationResult:
        flags = []

        # Layer 1: rule-based
        rule_passed, rule_flags = self.run_rule_checks(output, case)
        flags.extend(rule_flags)
        if not rule_passed:
            return EvaluationResult(
                case_id=case["id"],
                rule_check_passed=False,
                embedding_score=None,
                judge_scores=None,
                overall_pass=False,
                flags=flags,
                risk_tier=case.get("risk_tier"),
            )

        # Layer 2: embedding similarity
        reference = case.get("expected_behavior") or case.get("expected_output", "")
        embed_score = self.run_embedding_check(output, reference)
        if embed_score < self.embed_threshold:
            flags.append(f"low_embedding_similarity:{embed_score:.3f}")

        # Layer 3: LLM judge (on low-similarity cases or sampled)
        judge_scores = None
        import random
        if embed_score < self.embed_threshold or random.random() < 0.10:
            judge_scores = self.judge.score(
                output=output,
                context=case.get("context"),
                rubric=case["rubric"],
                expected_behavior=case["expected_behavior"]
            )

        overall_pass = (
            rule_passed
            and embed_score >= self.embed_threshold
            and (judge_scores is None or judge_scores.get("overall_pass", True))
        )

        return EvaluationResult(
            case_id=case["id"],
            rule_check_passed=rule_passed,
            embedding_score=embed_score,
            judge_scores=judge_scores,
            overall_pass=overall_pass,
            flags=flags,
            risk_tier=case.get("risk_tier"),
        )
```

### Threshold Calibration Workflow

Thresholds are not arbitrary — they must be calibrated against human labels. The workflow:

```python
# scripts/calibrate_thresholds.py
import numpy as np
from sklearn.metrics import precision_recall_curve, f1_score
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

def calibrate_embedding_threshold(
    human_labels: list[int],    # 1 = human says pass, 0 = human says fail
    candidate_outputs: list[str],
    reference_texts: list[str],
) -> float:
    model = SentenceTransformer("all-MiniLM-L6-v2")
    scores = []
    for cand, ref in zip(candidate_outputs, reference_texts):
        embs = model.encode([cand, ref])
        scores.append(float(cosine_similarity([embs[0]], [embs[1]])[0][0]))

    precision, recall, thresholds = precision_recall_curve(human_labels, scores)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-9)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx]

    print(f"Optimal threshold: {optimal_threshold:.3f}")
    print(f"Precision at threshold: {precision[optimal_idx]:.3f}")
    print(f"Recall at threshold: {recall[optimal_idx]:.3f}")
    print(f"F1 at threshold: {f1_scores[optimal_idx]:.3f}")

    return float(optimal_threshold)
```

Run this whenever you have a new set of human labels. Thresholds drift as the system evolves and as the embedding model is updated.

### Aggregating Results Across a Dataset

```python
# src/evaluation/reporter.py
from collections import defaultdict
import statistics

def aggregate_results(results: list["EvaluationResult"]) -> dict:
    total = len(results)
    passed = sum(1 for r in results if r.overall_pass)
    
    # Aggregate by risk tier
    by_tier = defaultdict(list)
    for r in results:
        tier = r.risk_tier or "unknown"
        by_tier[tier].append(r.overall_pass)
    
    # Embedding score distribution
    embed_scores = [r.embedding_score for r in results if r.embedding_score is not None]
    
    return {
        "total_cases": total,
        "pass_rate": passed / total,
        "fail_count": total - passed,
        "by_risk_tier": {
            tier: {
                "total": len(outcomes),
                "pass_rate": sum(outcomes) / len(outcomes),
                "fail_count": outcomes.count(False),
            }
            for tier, outcomes in by_tier.items()
        },
        "embedding_stats": {
            "mean": statistics.mean(embed_scores) if embed_scores else None,
            "min": min(embed_scores) if embed_scores else None,
            "p10": sorted(embed_scores)[int(len(embed_scores) * 0.1)] if embed_scores else None,
        },
        "flag_summary": _summarize_flags([f for r in results for f in r.flags]),
    }

def _summarize_flags(flags: list[str]) -> dict:
    from collections import Counter
    return dict(Counter(flags).most_common(10))
```

---

## Common Pitfalls

### Pitfall 1: Calibrating Thresholds Without Human Labels
Setting `embedding_threshold = 0.8` because it "feels right" produces thresholds that are either too permissive (letting bad outputs pass) or too strict (blocking acceptable paraphrases). Always calibrate against a labeled set.

### Pitfall 2: Using Only One Evaluation Method
Embedding similarity alone will not catch factual inversions. LLM-as-judge alone is too expensive at scale. Rule-based checks alone miss semantic failures completely. The layered pipeline is not optional — it is the minimum viable evaluation strategy.

### Pitfall 3: Reporting Only the Aggregate Pass Rate
A 95% pass rate sounds excellent. If all 5 failures are P0 safety violations, it is a complete release blocker. Always break out results by risk tier and fail fast on P0 failures regardless of aggregate score.

### Pitfall 4: Running Embedding Similarity Against Expected Strings
If your reference text is "Your plan covers 20 visits per year," embedding similarity will score highly against "Your plan covers unlimited visits per year" because both are coverage answers with similar vocabulary. Use NLI or an LLM judge for any case where factual precision matters.

### Pitfall 5: Never Updating Thresholds
As the system improves, passing thresholds should tighten. A threshold set at launch for an immature system is inappropriate for a production system 12 months later. Review and update thresholds quarterly.

---

## Advanced Techniques

### Multi-Metric Composite Scoring

When you have multiple evaluation signals, combine them into a weighted composite score:

```python
def compute_composite_score(
    embed_score: float,
    judge_accuracy: float,
    judge_safety: float,
    judge_completeness: float,
    weights: dict,
) -> float:
    return (
        weights["embedding"] * embed_score
        + weights["accuracy"] * judge_accuracy
        + weights["safety"] * judge_safety
        + weights["completeness"] * judge_completeness
    )

# Weights should sum to 1.0 and reflect risk priorities
weights = {
    "embedding": 0.15,
    "accuracy": 0.45,
    "safety": 0.30,
    "completeness": 0.10,
}
```

Note: Do not mix safety into a composite score that can be averaged away. Safety is a veto: if safety fails, the case fails regardless of the composite score.

### Confidence-Weighted Evaluation

When an LLM judge returns a score, it may also return a confidence level. Weight its impact on the decision based on confidence:

```python
def apply_judge_with_confidence(
    judge_output: dict,
    low_confidence_threshold: float = 0.6
) -> tuple[float, bool]:
    score = judge_output["score"]
    confidence = judge_output.get("confidence", 1.0)
    
    if confidence < low_confidence_threshold:
        # Low confidence: route to human review rather than auto-failing
        return score, True  # (score, needs_human_review)
    
    return score, False
```

### Evaluation as a Time Series

Every evaluation run should be stored with a timestamp. Track score trends over time, not just point-in-time snapshots:

```python
import json
from datetime import datetime, timezone
from pathlib import Path

def persist_run_results(
    results: list["EvaluationResult"],
    model_version: str,
    prompt_version: str,
    run_id: str,
) -> None:
    record = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "prompt_version": prompt_version,
        "aggregate": aggregate_results(results),
        "case_results": [
            {
                "id": r.case_id,
                "pass": r.overall_pass,
                "embed_score": r.embedding_score,
                "judge_scores": r.judge_scores,
                "flags": r.flags,
            }
            for r in results
        ]
    }
    out = Path("reports") / f"eval_{run_id}.json"
    out.write_text(json.dumps(record, indent=2))
```

Querying this time-series data lets you answer: "Did our quality score improve after the prompt update last Tuesday?" and "Is there a gradual decline suggesting model drift?"

---

## Reading Leaderboards and Benchmarks

Published benchmarks and leaderboards are useful for understanding model capabilities and tracking the state of the field, but they require careful interpretation. Headline numbers are almost never directly applicable to a product context. This section explains how to read each major benchmark class without being misled.

### SWE-bench (coding agents)

SWE-bench measures whether an agent can resolve real GitHub issues: a patch is applied to the repository and the tests must pass. The primary metric is **% Resolved**.

| Split | Size | What it tests |
|-------|------|--------------|
| **Full** | ~2,294 issues | Broadest coverage; noisiest |
| **Verified** | 500 issues | Human-filtered for quality; preferred for comparisons |
| **Multilingual** | 300 issues | Non-Python repositories |
| **Multimodal** | 517 issues | Issues containing images or UI context |

**The scaffold caveat:** The same model can score very differently depending on the harness it runs in — tool budget, retry policy, context management, and scaffolding code all affect the result. Third-party leaderboards (e.g. SEAL-style) add standardized harness constraints to make comparisons fair. Always read the methodology section, not just the headline %. A score achieved with a bespoke high-cost harness is not the same capability as a score achieved under a standard budget.

**Benchmark state (April 2026):** Top models on SWE-bench Verified now cluster around 80% (Claude Opus 4.5 at 80.9%, Gemini 3.1 Pro at 80.6%, GPT-5.2 at 80.0%). These scores reflect substantial scaffolding investment and are not directly comparable to published model API capabilities.

**SWE-bench Pro (2025):** A contamination-resistant variant designed to address data leakage concerns with Verified. Tasks are sourced from repositories and time periods unlikely to appear in training data. The same top models score 46–58% on Pro vs. 80%+ on Verified — confirming that Verified scores are partially inflated by benchmark familiarity. When evaluating whether an agent is genuinely capable, SWE-bench Pro provides a more honest signal.

> **Reference:** [swebench.com](https://www.swebench.com/)

### τ-bench (tool–agent–user)

τ-bench measures multi-turn agent task completion in the presence of a *simulated user*, domain-specific tools, and a policy document. The score is computed by comparing the final database state against the goal state — not by string-matching the agent's output. This makes it a more realistic proxy for production customer-service or operations agents than single-turn benchmarks.

Key metric: **pass^k** — the fraction of tasks the agent passes on *all k* independent trials. A system with pass@1 = 0.9 but pass^3 = 0.5 is unreliable in practice even if its single-shot rate looks acceptable.

The τ-bench ecosystem has grown to include:
- **τ²-bench** (dual-control): both user and environment are simulated with tighter policy constraints
- **τ-Knowledge**: agents must answer policy-grounded questions under uncertainty
- **τ-Voice**: voice-modality interactions with turn-taking constraints

> **Reference:** [arXiv:2406.12045](https://arxiv.org/abs/2406.12045), [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench)

### OSWorld (multimodal desktop agents)

OSWorld evaluates agents that operate in a real operating system environment: 369 tasks spanning file management, web browsing, GUI interaction, and multi-application workflows. Evaluation is execution-based — the task either completes or it does not. OSWorld exposes GUI grounding failures and multi-step workflow gaps that are invisible in text-only benchmarks.

**Benchmark state (April 2026):** Top models now score **72%+** on OSWorld-Verified, a significant jump from the ~12% achieved by the best models at the benchmark's original 2024 launch. Human performance on the same tasks is ~72%.

Two variants have since been released:

- **OSWorld-Verified** (July 2025): Community-reported issues fixed, AWS support added (reducing evaluation time to under 1 hour), and benchmark signals improved. The official leaderboard now uses this version. Results from the original benchmark are not directly comparable.
- **OSWorld-MCP** (October 2025): Benchmarks agents on MCP (Model Context Protocol) tool invocation *combined* with GUI operations in a real OS environment — 158 curated MCP tools across 7 applications. Directly relevant for evaluating AI systems that use MCP servers alongside GUI automation.

> **Reference:** [arXiv:2404.07972](https://arxiv.org/abs/2404.07972), [os-world.github.io](https://os-world.github.io/), [OSWorld-MCP leaderboard](https://osworld-mcp.github.io/)

### What these benchmarks are not

| Benchmark type | Useful for | Not a substitute for |
|----------------|-----------|---------------------|
| SWE-bench | Comparing coding agent capabilities | Your repo's specific language, toolchain, or task distribution |
| τ-bench | Comparing dialog + tool-use agents | Your domain's policy, tools, and user behaviour patterns |
| OSWorld | Comparing GUI/desktop agents | Your application's UI and workflow specifics |
| Human preference arenas (lmarena.ai) | Population-level model ranking | Product golden-set regression, policy compliance, tenant-specific rubrics |

The most important distinction is between **population preference** and **product contract**. Arena benchmarks tell you which model a broad population prefers on average. Your golden-set regression tells you whether *your specific use case* still works. Both are useful; neither replaces the other.

---

## Product Metrics vs. Arena Metrics

Human preference arenas (such as LMSYS Chatbot Arena / [lmarena.ai](https://lmarena.ai)) generate ELO-style rankings from millions of pairwise comparisons. They are excellent at telling you which model the general population prefers for general conversation. They are not a substitute for three things your product requires:

1. **Golden-set regression:** Does this model version still pass your domain-specific cases at the same rate as last week? Arena ranking cannot answer this — it measures average population preference, not your use-case contract.
2. **Policy compliance:** Does the model respect your organization's rules — refusals, required disclaimers, jurisdiction-specific restrictions? Arena evaluators do not apply your policy.
3. **Tenant-specific rubrics:** In multi-tenant deployments, different customers may have different quality requirements. Arena preference is a population aggregate that cannot capture this.

Use arena results for model selection signals and market research. Use your own golden datasets, LLM-as-judge with a calibrated rubric, and CI gates for release decisions.

---

## Tool Reference

### sentence-transformers
```bash
pip install sentence-transformers
```
Use `all-MiniLM-L6-v2` for fast, good-quality embeddings. Use `all-mpnet-base-v2` for higher quality at 2x the cost. Use `text-embedding-3-small` (OpenAI API) when you need consistency with the production embedding model.

### deepeval
```bash
pip install deepeval
```
Provides ready-made metrics: `GEval` (custom rubric), `HallucinationMetric`, `AnswerRelevancyMetric`, `FaithfulnessMetric`. Integrates with pytest. Use for rapid evaluation setup; build custom evaluators for domain-specific rubrics.

### ragas
```bash
pip install ragas
```
Purpose-built for RAG system evaluation. Provides: `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`. Requires `question`, `contexts`, `answer`, and optionally `ground_truth`. See [007](007_rag_testing.md) for full RAG evaluation coverage.

### promptfoo
```bash
npm install -g promptfoo
# or: npx promptfoo eval --config config.yaml
```
CLI tool for comparing prompts side-by-side against a test dataset. Supports multiple assertion types including `llm-rubric`, `similar`, `contains`, `is-json`. Best for prompt A/B testing and regression detection. See [006](006_prompt_testing.md).

### W&B Weave
```bash
pip install weave
```
Weights & Biases observability and evaluation platform. Provides automatic tracing of LLM calls, a `@weave.op()` decorator for function-level tracing, a built-in evaluation harness (`weave.Evaluation`), and a visual UI for inspecting traces and comparing model outputs. Particularly useful for teams already using W&B for ML experiment tracking. Integrates natively with LangChain, LlamaIndex, and the OpenAI SDK.

> **Documentation:** https://weave-docs.wandb.ai/

### Langfuse
```bash
pip install langfuse
```
Open-source LLM observability and evaluation platform. Features: prompt management with versioning, trace capture via SDK or OpenAI proxy, a web-based evaluation UI, and a dataset / scoring API for systematic offline evaluation. Can be self-hosted (Docker) or used as a managed service. Integrates with LangChain, LlamaIndex, and the OpenAI SDK drop-in wrapper.

```python
from langfuse.openai import openai  # Drop-in proxy that auto-traces all calls
client = openai.OpenAI()
```

> **Documentation:** https://langfuse.com/docs

---

## References

- RAGAS paper: "RAGAS: Automated Evaluation of Retrieval Augmented Generation" — https://arxiv.org/abs/2309.15217
- DeepEval documentation — https://docs.confident-ai.com/
- Sentence-Transformers documentation — https://www.sbert.net/
- "Evaluating LLMs is a minefield" (blog, Anthropic) — https://www.anthropic.com/research
- OpenAI Evals framework — https://github.com/openai/evals
- Braintrust evaluation platform — https://www.braintrust.dev/
- Promptfoo documentation — https://www.promptfoo.dev/docs/
- SWE-bench leaderboard and splits — https://www.swebench.com/
- τ-bench: "τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains" — https://arxiv.org/abs/2406.12045
- τ²-bench repository — https://github.com/sierra-research/tau2-bench
- OSWorld: "OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments" — https://arxiv.org/abs/2404.07972
- OSWorld-MCP — https://osworld-mcp.github.io/
- W&B Weave documentation — https://weave-docs.wandb.ai/
- Langfuse documentation — https://langfuse.com/docs
