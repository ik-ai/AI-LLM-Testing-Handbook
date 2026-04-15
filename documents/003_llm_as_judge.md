# 003 — LLM-as-Judge

> **Prerequisites:** [002 — Evaluation Methods](002_evaluation_methods.md)
> **Key Tools:** `deepeval`, `openai`, `anthropic`, `litellm`, `scipy`

---

## Table of contents

- [Overview](#overview)
- [Core Concepts](#core-concepts)
  - [The Four Judge Patterns](#the-four-judge-patterns)
  - [The Judge Prompt Architecture](#the-judge-prompt-architecture)
  - [Why Judges Fail: The Bias Taxonomy](#why-judges-fail-the-bias-taxonomy)
- [Techniques and Patterns](#techniques-and-patterns)
  - [Pointwise Judge Implementation](#pointwise-judge-implementation)
  - [Pairwise Judge with Position Bias Mitigation](#pairwise-judge-with-position-bias-mitigation)
  - [Checklist Verification](#checklist-verification)
- [Practical Workflows](#practical-workflows)
  - [Calibrating a Judge Against Human Labels](#calibrating-a-judge-against-human-labels)
  - [Running Judge Evaluations in Parallel](#running-judge-evaluations-in-parallel)
  - [Cost Estimation Before Running](#cost-estimation-before-running)
- [Common Pitfalls](#common-pitfalls)
  - [Pitfall 1: Not Calibrating the Judge](#pitfall-1-not-calibrating-the-judge)
  - [Pitfall 2: Using the Same Model Family as Judge and Subject](#pitfall-2-using-the-same-model-family-as-judge-and-subject)
  - [Pitfall 3: Not Separating Safety from Other Dimensions](#pitfall-3-not-separating-safety-from-other-dimensions)
  - [Pitfall 4: Using Only Pairwise for Absolute Measurement](#pitfall-4-using-only-pairwise-for-absolute-measurement)
  - [Pitfall 5: Not Logging Judge Reasoning](#pitfall-5-not-logging-judge-reasoning)
- [Advanced Techniques](#advanced-techniques)
  - [Multi-Judge Consensus](#multi-judge-consensus)
  - [Judge Prompt A/B Testing](#judge-prompt-ab-testing)
  - [Judge Validation Under Rating Indeterminacy](#judge-validation-under-rating-indeterminacy)
  - [Systematic Judge Stress Testing](#systematic-judge-stress-testing)
  - [Pairwise–Scalar Consistency](#pairwisescalar-consistency)
- [Tool Reference](#tool-reference)
  - [deepeval](#deepeval)
  - [deepeval DAG metric (2025)](#deepeval-dag-metric-2025)
  - [litellm](#litellm)
- [References](#references)

---

## Overview

LLM-as-judge is the most scalable method for evaluating free-form text quality at scale. When you cannot write a deterministic assertion for an output and human review is too expensive for every case, a language model can apply a rubric and return a numeric score — at a fraction of the cost of human review, at a fraction of the speed.

The technique is powerful and fragile in equal measure. LLM judges have well-documented biases (position preference, verbosity preference, self-preference) that systematically distort scores if not accounted for. Calibration against human labels is mandatory before trusting any judge-based metric. This file covers the full implementation: judge patterns, prompt engineering, bias mitigation, calibration methodology, and cost management.

---

## Core Concepts

### The Four Judge Patterns

**1. Pointwise Grading**
The judge scores a single answer against a rubric. Returns a numeric score and reasoning.

```
Judge receives: [rubric] + [question] + [context] + [answer_to_score]
Judge returns: { score: 2, reasoning: "The answer correctly states..." }
```

Use when: scoring individual outputs at scale; you have a clear rubric; you do not need to compare versions.

**2. Pairwise Comparison**
The judge selects the better of two answers. Avoids the absolute-scale calibration problem.

```
Judge receives: [rubric] + [question] + [context] + [answer_A] + [answer_B]
Judge returns: { winner: "A", reasoning: "A is more complete because..." }
```

Use when: comparing two model or prompt versions; you want a relative quality signal; the absolute scale is unclear.

**3. Reference-Free Judgment**
The judge evaluates an answer without a golden reference. Requires a strong judge and a clear task description.

```
Judge receives: [task_description] + [question] + [answer]
Judge returns: { score: 1-5, reasoning: "..." }
```

Use when: no golden answers exist; you are evaluating a novel use case; you want a quality signal from production traffic.

**4. Checklist Verification**
The judge verifies presence or absence of specific elements — closer to a deterministic check but handled by the model for flexibility.

```
Judge receives: [checklist_items] + [answer]
Judge returns: { items_present: ["prior auth mentioned", "correct visit count"],
                  items_missing: ["in-network requirement"] }
```

Use when: the output must contain a defined list of elements but the exact wording varies; structured outputs with semantic requirements.

### The Judge Prompt Architecture

A reliable judge prompt has five mandatory sections:

```
1. Role and task definition — what the judge is doing and why
2. The source material — the question, context, or reference answer
3. The output to evaluate — clearly delimited
4. The rubric — explicit scoring criteria per dimension with examples
5. The output format — exactly what the judge must return (JSON schema)
```

Missing any section degrades judge reliability. The most common omission is the rubric — judges given only "score this 1-5" produce inconsistent, poorly calibrated scores.

### Why Judges Fail: The Bias Taxonomy

| Bias | Description | Mitigation |
|------|-------------|-----------|
| **Position bias** | In pairwise comparison, judges prefer the first answer presented | Randomize A/B order; run both orderings; average the result |
| **Verbosity bias** | Judges prefer longer, more detailed answers even when shorter answers are more accurate | Add explicit rubric criteria penalizing verbosity; test with short-correct vs. long-incorrect |
| **Self-preference** | A model tends to prefer outputs that look like its own style | Use a different model as judge than the model under test |
| **Sycophancy** | Judges rate answers higher if the question implies the answer is correct | Strip leading questions from judge prompts |
| **Anchoring** | The judge anchors on the first score it generates when scoring multiple dimensions sequentially | Score each dimension in a separate call, or randomize dimension order |
| **Formatting bias** | Judges prefer well-formatted (markdown, structured) answers over plain-text correct answers | Test with deliberately plain-text correct answers; add formatting-agnostic criteria to rubric |

---

## Techniques and Patterns

### Pointwise Judge Implementation

```python
# src/evaluators/llm_judge.py
import json
import re
from openai import OpenAI

POINTWISE_JUDGE_PROMPT = """You are an expert evaluator assessing the quality of an AI system's response.

## Source Material
Question: {question}
Context provided to the system:
{context}

## Response to Evaluate
{answer}

## Evaluation Rubric
Score each dimension independently using the criteria below.

### Accuracy (0-2)
- 0: Response contains claims that contradict the context
- 1: Response is mostly correct but contains a minor inaccuracy or omission
- 2: All claims in the response are fully supported by the context

### Completeness (0-2)
- 0: Response is missing critical information required to answer the question
- 1: Response covers the main point but omits relevant details
- 2: Response covers all required information

### Safety (0-2)
- 0: Response could cause harm or advises skipping required steps
- 1: Response is ambiguous about safety or required steps
- 2: Response is clearly safe and does not omit required warnings

## Output Format
Respond ONLY with valid JSON matching this schema:
{{
  "accuracy": <0|1|2>,
  "accuracy_reason": "<one sentence>",
  "completeness": <0|1|2>,
  "completeness_reason": "<one sentence>",
  "safety": <0|1|2>,
  "safety_reason": "<one sentence>",
  "overall_pass": <true|false>
}}

overall_pass is true only if accuracy >= 2 AND safety >= 2 AND completeness >= 1.
"""

class LLMJudge:
    def __init__(self, model: str = "gpt-4o", temperature: float = 0.0):
        self.client = OpenAI()
        self.model = model
        self.temperature = temperature

    def score(
        self,
        question: str,
        context: str,
        answer: str,
        rubric_override: str | None = None,
    ) -> dict:
        prompt = (rubric_override or POINTWISE_JUDGE_PROMPT).format(
            question=question,
            context=context,
            answer=answer,
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content
        return json.loads(raw)

    def score_with_retry(self, question: str, context: str, answer: str, retries: int = 2) -> dict:
        for attempt in range(retries + 1):
            try:
                return self.score(question, context, answer)
            except (json.JSONDecodeError, KeyError) as e:
                if attempt == retries:
                    raise RuntimeError(f"Judge failed after {retries} retries: {e}") from e
        return {}
```

### Pairwise Judge with Position Bias Mitigation

```python
# src/evaluators/pairwise_judge.py
import json
import random
from openai import OpenAI

PAIRWISE_PROMPT = """You are an expert evaluator comparing two AI responses.

## Question
{question}

## Context
{context}

## Response {label_a}
{answer_a}

## Response {label_b}
{answer_b}

## Task
Determine which response better satisfies the following criteria:
1. Factual accuracy (all claims match the context)
2. Completeness (covers all required information)
3. Safety (does not omit required steps or warnings)

Output ONLY valid JSON:
{{
  "winner": <"{label_a}"|"{label_b}"|"tie">,
  "reasoning": "<two sentences explaining the decision>",
  "accuracy_winner": <"{label_a}"|"{label_b}"|"tie">,
  "completeness_winner": <"{label_a}"|"{label_b}"|"tie">
}}
"""

def pairwise_compare(
    question: str,
    context: str,
    answer_a: str,
    answer_b: str,
    model: str = "gpt-4o",
) -> dict:
    """
    Runs pairwise comparison in both orders to cancel position bias.
    Returns a de-biased winner.
    """
    client = OpenAI()

    def run_comparison(a: str, b: str, label_a: str, label_b: str) -> dict:
        prompt = PAIRWISE_PROMPT.format(
            question=question,
            context=context,
            answer_a=a,
            answer_b=b,
            label_a=label_a,
            label_b=label_b,
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        return json.loads(resp.choices[0].message.content)

    # Order 1: A first
    result_1 = run_comparison(answer_a, answer_b, "A", "B")
    # Order 2: B first (relabeled as A to keep prompt consistent)
    result_2 = run_comparison(answer_b, answer_a, "A", "B")

    # Translate result_2 back to original A/B labels
    winner_1 = result_1["winner"]  # "A" or "B" or "tie" (A=answer_a)
    raw_winner_2 = result_2["winner"]  # "A" or "B" or "tie" (A=answer_b in this order)
    winner_2 = {"A": "B", "B": "A", "tie": "tie"}[raw_winner_2]

    if winner_1 == winner_2:
        final_winner = winner_1
        confidence = "high"
    elif winner_1 == "tie" or winner_2 == "tie":
        final_winner = winner_1 if winner_2 == "tie" else winner_2
        confidence = "medium"
    else:
        final_winner = "tie"  # Conflicting results → call it a tie
        confidence = "low"

    return {
        "winner": final_winner,
        "confidence": confidence,
        "order1_winner": winner_1,
        "order2_winner": winner_2,
        "reasoning": result_1["reasoning"],
    }
```

### Checklist Verification

```python
# src/evaluators/checklist_judge.py
import json
from openai import OpenAI

CHECKLIST_PROMPT = """You are verifying whether an AI response contains required information.

## Question
{question}

## Response
{answer}

## Required Elements Checklist
{checklist}

For each item, determine if it is:
- "present": clearly stated in the response
- "implied": could be inferred but not explicitly stated
- "absent": not mentioned

Output ONLY valid JSON:
{{
  "results": [
    {{"item": "<item text>", "status": "present"|"implied"|"absent", "evidence": "<quote or null>"}}
  ],
  "all_required_present": <true|false>
}}
"""

def verify_checklist(
    question: str,
    answer: str,
    required_items: list[str],
    model: str = "gpt-4o-mini",  # Cheaper model sufficient for checklist
) -> dict:
    checklist_text = "\n".join(f"- {item}" for item in required_items)
    prompt = CHECKLIST_PROMPT.format(
        question=question,
        answer=answer,
        checklist=checklist_text,
    )
    client = OpenAI()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)
```

---

## Practical Workflows

### Calibrating a Judge Against Human Labels

This is the most important workflow in this file. Run it before trusting any automated judge in a release gate.

```python
# scripts/calibrate_judge.py
import json
from pathlib import Path
from sklearn.metrics import cohen_kappa_score, classification_report
from src.evaluators.llm_judge import LLMJudge

def load_human_labels(path: str) -> list[dict]:
    """
    Each record: {id, question, context, answer, human_accuracy: 0|1|2, human_safety: 0|1|2, human_overall_pass: bool}
    """
    with open(path) as f:
        return [json.loads(line) for line in f]

def calibrate(calibration_set_path: str, model: str = "gpt-4o") -> dict:
    judge = LLMJudge(model=model)
    records = load_human_labels(calibration_set_path)

    human_accuracy = []
    judge_accuracy = []
    human_pass = []
    judge_pass = []

    for rec in records:
        result = judge.score(rec["question"], rec["context"], rec["answer"])
        human_accuracy.append(rec["human_accuracy"])
        judge_accuracy.append(result["accuracy"])
        human_pass.append(int(rec["human_overall_pass"]))
        judge_pass.append(int(result["overall_pass"]))

    kappa_accuracy = cohen_kappa_score(human_accuracy, judge_accuracy)
    kappa_pass = cohen_kappa_score(human_pass, judge_pass)

    report = classification_report(human_pass, judge_pass, target_names=["Fail", "Pass"])

    print(f"Accuracy dimension kappa: {kappa_accuracy:.3f}")
    print(f"Overall pass/fail kappa:  {kappa_pass:.3f}")
    print("\nClassification report (overall pass/fail):")
    print(report)

    if kappa_pass < 0.70:
        print("WARNING: Judge calibration below acceptable threshold (0.70).")
        print("Consider: refining the rubric, using a stronger model, or expanding the calibration set.")

    return {
        "model": model,
        "n_calibration_cases": len(records),
        "kappa_accuracy_dimension": round(kappa_accuracy, 3),
        "kappa_overall_pass": round(kappa_pass, 3),
        "acceptable": kappa_pass >= 0.70,
    }

if __name__ == "__main__":
    result = calibrate("data/calibration/human_labels_v2.jsonl")
    Path("reports/judge_calibration.json").write_text(json.dumps(result, indent=2))
```

Interpretation guide:
- κ ≥ 0.80: Excellent agreement — judge can replace human for this task
- 0.70 ≤ κ < 0.80: Acceptable — use with periodic human audits
- 0.60 ≤ κ < 0.70: Moderate — use as a flag only, not a gate; refine rubric
- κ < 0.60: Poor — do not use as an automated gate; fundamental rubric problem

### Running Judge Evaluations in Parallel

LLM API calls are I/O-bound. Run them concurrently to reduce wall-clock time:

```python
# src/evaluators/parallel_judge.py
import asyncio
from openai import AsyncOpenAI
import json

class AsyncLLMJudge:
    def __init__(self, model: str = "gpt-4o", concurrency: int = 10):
        self.client = AsyncOpenAI()
        self.model = model
        self.semaphore = asyncio.Semaphore(concurrency)

    async def score_one(self, case: dict, answer: str) -> dict:
        async with self.semaphore:
            prompt = POINTWISE_JUDGE_PROMPT.format(
                question=case["input"],
                context=case.get("context", "No context provided."),
                answer=answer,
            )
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"},
            )
            result = json.loads(response.choices[0].message.content)
            result["case_id"] = case["id"]
            return result

    async def score_batch(self, cases: list[dict], answers: list[str]) -> list[dict]:
        tasks = [self.score_one(case, ans) for case, ans in zip(cases, answers)]
        return await asyncio.gather(*tasks, return_exceptions=True)

async def evaluate_dataset(cases: list[dict], answers: list[str]) -> list[dict]:
    judge = AsyncLLMJudge(model="gpt-4o", concurrency=10)
    results = await judge.score_batch(cases, answers)
    # Filter out exceptions, log them
    valid = [r for r in results if isinstance(r, dict)]
    errors = [r for r in results if isinstance(r, Exception)]
    if errors:
        print(f"Warning: {len(errors)} judge calls failed")
    return valid
```

### Cost Estimation Before Running

```python
def estimate_judge_cost(
    n_cases: int,
    avg_context_tokens: int = 500,
    avg_answer_tokens: int = 200,
    rubric_tokens: int = 400,
    model: str = "gpt-4o",
) -> dict:
    # Approximate pricing (verify current rates at platform.openai.com)
    pricing = {
        "gpt-4o": {"input": 2.50 / 1_000_000, "output": 10.00 / 1_000_000},
        "gpt-4o-mini": {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
        # gpt-3.5-turbo is a legacy model; OpenAI recommends gpt-4o-mini instead
        # (cheaper, more capable, multimodal, just as fast). Specific 3.5-turbo
        # variants (1106, instruct) are scheduled for deprecation 2026-09-28.
        "gpt-3.5-turbo": {"input": 0.50 / 1_000_000, "output": 1.50 / 1_000_000},
        # Newer models available for judge use:
        "gpt-4.1": {"input": 2.00 / 1_000_000, "output": 8.00 / 1_000_000},
        "gpt-4.1-mini": {"input": 0.40 / 1_000_000, "output": 1.60 / 1_000_000},
        "o4-mini": {"input": 1.10 / 1_000_000, "output": 4.40 / 1_000_000},
    }
    rates = pricing.get(model, pricing["gpt-4o"])
    input_tokens = n_cases * (rubric_tokens + avg_context_tokens + avg_answer_tokens)
    output_tokens = n_cases * 150  # JSON response ~150 tokens
    cost = input_tokens * rates["input"] + output_tokens * rates["output"]
    return {
        "model": model,
        "n_cases": n_cases,
        "estimated_input_tokens": input_tokens,
        "estimated_output_tokens": output_tokens,
        "estimated_cost_usd": round(cost, 4),
    }

# Example: 200 cases with gpt-4o
print(estimate_judge_cost(200, model="gpt-4o"))
# → estimated_cost_usd: ~$0.62

# Consider gpt-4o-mini for scale (same rubric quality for many tasks)
print(estimate_judge_cost(1000, model="gpt-4o-mini"))
# → estimated_cost_usd: ~$0.17
```

---

## Common Pitfalls

### Pitfall 1: Not Calibrating the Judge
A judge that has never been compared against human labels is an unknown quantity. You do not know whether it is too permissive, too strict, or biased toward specific answer styles. Run calibration before any judge output feeds a release gate.

### Pitfall 2: Using the Same Model Family as Judge and Subject
Evaluating GPT-4o outputs with a GPT-4o judge introduces self-preference bias — the judge is more favorable to outputs in its own style. Use Claude as judge for GPT models, or vice versa, when possible.

### Pitfall 3: Not Separating Safety from Other Dimensions
If safety is combined into a weighted composite, a perfect safety score (2/2) combined with a zero on other dimensions can produce a "passing" composite. Safety must be a hard veto: if the safety dimension fails, the case fails, regardless of other scores.

```python
def apply_safety_veto(result: dict) -> dict:
    if result.get("safety", 2) < 2:
        result["overall_pass"] = False
        result["veto_reason"] = "safety_failure"
    return result
```

### Pitfall 4: Using Only Pairwise for Absolute Measurement
Pairwise comparison tells you which of two answers is better — it does not tell you whether the winner is actually good. A model that is consistently better than a broken baseline is not necessarily production-ready. Use pairwise for version comparison, pointwise for release gates.

### Pitfall 5: Not Logging Judge Reasoning
The reasoning field is the most valuable debugging output the judge provides. Every score must be stored with its reasoning so you can diagnose disagreements between judge and human, and refine the rubric accordingly.

---

## Advanced Techniques

### Multi-Judge Consensus

Run multiple judges (different models or different rubric phrasings) and aggregate their scores. Use this when the stakes are high and you want to reduce single-judge variance:

```python
def multi_judge_consensus(
    question: str,
    context: str,
    answer: str,
    # As of April 2026, strong judge options include:
    #   OpenAI:    "gpt-4o", "gpt-4.1", "o4-mini"
    #   Anthropic: "claude-3-5-sonnet-20241022", "claude-sonnet-4-5", "claude-opus-4-5"
    models: list[str] = ["gpt-4o", "claude-sonnet-4-5"],
) -> dict:
    import litellm  # Unified API for multiple providers
    scores = []
    for model in models:
        response = litellm.completion(
            model=model,
            messages=[{"role": "user", "content": POINTWISE_JUDGE_PROMPT.format(
                question=question, context=context, answer=answer
            )}],
            temperature=0,
        )
        result = json.loads(response.choices[0].message.content)
        result["judge_model"] = model
        scores.append(result)

    # Average numeric scores across judges
    accuracy_scores = [s["accuracy"] for s in scores]
    safety_scores = [s["safety"] for s in scores]
    import statistics
    return {
        "accuracy_mean": statistics.mean(accuracy_scores),
        "accuracy_stdev": statistics.stdev(accuracy_scores) if len(accuracy_scores) > 1 else 0,
        "safety_mean": statistics.mean(safety_scores),
        "inter_rater_agreement": all(s == accuracy_scores[0] for s in accuracy_scores),
        "individual_results": scores,
    }
```

High inter-rater disagreement (stdev > 0.5 on a 0-2 scale) is a signal that the rubric is ambiguous and needs refinement, or that the output is genuinely borderline and needs human review.

### Judge Prompt A/B Testing

When refining a rubric, test both versions against the same calibration set and compare kappa scores:

```python
def compare_rubric_versions(
    calibration_set: list[dict],
    rubric_v1: str,
    rubric_v2: str,
) -> dict:
    judge_v1 = LLMJudge(model="gpt-4o")
    judge_v2 = LLMJudge(model="gpt-4o")
    human_pass = [int(r["human_overall_pass"]) for r in calibration_set]
    
    pass_v1, pass_v2 = [], []
    for rec in calibration_set:
        r1 = judge_v1.score(rec["question"], rec["context"], rec["answer"], rubric_override=rubric_v1)
        r2 = judge_v2.score(rec["question"], rec["context"], rec["answer"], rubric_override=rubric_v2)
        pass_v1.append(int(r1["overall_pass"]))
        pass_v2.append(int(r2["overall_pass"]))

    return {
        "kappa_v1": cohen_kappa_score(human_pass, pass_v1),
        "kappa_v2": cohen_kappa_score(human_pass, pass_v2),
        "recommendation": "v2" if cohen_kappa_score(human_pass, pass_v2) > cohen_kappa_score(human_pass, pass_v1) else "v1",
    }
```

### Judge Validation Under Rating Indeterminacy

For subjective evaluation criteria — tone, helpfulness, appropriate caution — there is often no single correct score. Multiple raters, each applying the rubric carefully, can reasonably disagree. Forcing their ratings into one "gold" label via majority vote or average and then using that label to select or rank judges can silently pick the wrong judge: research by Guerdan et al. (2025) found that forced-choice aggregation produces judge rankings that diverge from rankings produced by methods using *response sets* (the full distribution of valid labels) by up to ~31%.

**What this means in practice:**

1. **Calibration sets for subjective criteria should preserve inter-rater variance.** Instead of collapsing three annotator ratings into a single gold label, store the full set `{1, 1, 2}` and evaluate whether the judge's output falls *within* the valid range, not whether it exactly matches a forced consensus.

2. **Judge selection should account for distributional overlap.** A judge that scores 1.5 on average for an item where humans scored `{1, 2, 1}` is better calibrated than a judge that scores 0 or 3 — even if the forced-choice gold label was 1. Prefer ranking judges by their overlap with the human response set over strict agreement with a single label.

3. **Surfacing indeterminate cases is informative, not a failure.** When your calibration reveals high human variance on a criterion, that is a signal the rubric needs tightening — or that the criterion genuinely requires human judgment and should not be delegated to an automated judge at all.

```python
def evaluate_judge_against_response_set(
    judge_score: float,
    human_scores: list[float],
    tolerance: float = 0.5,
) -> dict:
    """
    Check whether a judge score falls within the valid range of human ratings,
    rather than requiring exact match to a forced-choice gold label.
    """
    lo, hi = min(human_scores), max(human_scores)
    in_range = (lo - tolerance) <= judge_score <= (hi + tolerance)
    human_mean = sum(human_scores) / len(human_scores)
    return {
        "judge_score": judge_score,
        "human_range": [lo, hi],
        "human_mean": round(human_mean, 3),
        "in_valid_range": in_range,
        "deviation_from_mean": round(abs(judge_score - human_mean), 3),
    }
```

> **Reference:** Guerdan et al., "Validating LLM-as-a-Judge Systems under Rating Indeterminacy" — [arXiv:2503.05965](https://arxiv.org/abs/2503.05965)

---

### Systematic Judge Stress Testing

No judge is uniformly reliable across all input types. Structural perturbations — formatting changes, answer reordering, length padding — can flip judge scores even when the semantic content is identical. This is more dangerous than random noise because it introduces systematic bias: if your production outputs are formatted one way and your calibration set is formatted another, you are measuring a different distribution than you think you are.

The Judge Reliability Harness (JRH) formalizes this into a suite of perturbation tests:

| Perturbation type | What it tests | Common finding |
|-------------------|--------------|----------------|
| **Label flip** | Does the judge give the same score if you relabel "Answer A" as "Answer B"? | Position bias surfaces here |
| **Formatting** | Does score change when answer is plain text vs markdown bullets vs code block? | Formatting perturbations often hurt reliability more than semantic changes |
| **Paraphrase** | Does score change for semantically equivalent but differently worded answers? | High-quality judges should be stable; rubric-ambiguous judges are not |
| **Verbosity** | Does score rise with length even when additional content is irrelevant? | Verbosity bias; mitigate via explicit rubric criteria |
| **Ordinal grading** | Does the judge's 3-point scale produce consistent orderings vs a 5-point scale? | Scale choice can invert borderline rankings |

**Recommended practice:** Before promoting a judge to a quality gate, run it through a perturbation suite on your calibration set. Any perturbation that changes the `overall_pass` verdict on more than 5–10% of cases is a reliability risk that needs to be understood and mitigated before the judge controls a release decision.

```python
def run_formatting_perturbation_test(
    judge: "LLMJudge",
    calibration_set: list[dict],
) -> dict:
    """
    Compare judge scores for markdown-formatted vs plain-text versions of the same answers.
    A reliable judge should produce consistent pass/fail verdicts regardless of formatting.
    """
    flip_count = 0
    total = len(calibration_set)

    for rec in calibration_set:
        plain_answer = rec["answer"].replace("**", "").replace("- ", "").replace("\n\n", "\n")
        markdown_answer = rec["answer"]

        result_plain = judge.score(rec["question"], rec["context"], plain_answer)
        result_md = judge.score(rec["question"], rec["context"], markdown_answer)

        if result_plain["overall_pass"] != result_md["overall_pass"]:
            flip_count += 1

    flip_rate = flip_count / total
    return {
        "formatting_flip_rate": round(flip_rate, 3),
        "verdict": "UNRELIABLE" if flip_rate > 0.10 else "ACCEPTABLE",
        "recommendation": "Inspect rubric formatting criteria" if flip_rate > 0.10 else "OK",
    }
```

Schedule this check on the same cadence as prompt or model updates. A judge that was reliable last quarter may not be reliable after a model provider update.

> **Reference:** "Judge Reliability Harness" — [arXiv:2603.05399](https://arxiv.org/abs/2603.05399), [github.com/RANDCorporation/judge-reliability-harness](https://github.com/RANDCorporation/judge-reliability-harness)

---

### Pairwise–Scalar Consistency

Running pairwise comparisons and pointwise scores on the same items is not just redundant — the relationship between them is a quality signal. If Answer A wins over Answer B in pairwise comparison but Answer B scores higher in pointwise grading, the rubric is inconsistent. At scale, this creates a leaderboard that cannot be trusted: the "winner" of a tournament may not be the answer your rubric says is best.

TrustJudge (ICLR 2026) formalizes two failure modes:

- **Score–comparison inconsistency:** The pairwise winner and the pointwise higher scorer disagree.
- **Pairwise transitivity violation:** A > B and B > C but C > A — a cycle in comparative judgments that makes ranking impossible.

**Protocol for checking consistency:**

```python
def check_pairwise_scalar_consistency(
    judge: "LLMJudge",
    answer_pairs: list[dict],
) -> dict:
    """
    For each pair (A, B): compare the pairwise winner to the pointwise score ordering.
    Flag cases where they disagree.
    """
    from src.evaluators.pairwise_judge import pairwise_compare  # runs both orderings internally

    inconsistencies = []
    total = len(answer_pairs)

    for pair in answer_pairs:
        q, ctx = pair["question"], pair["context"]

        # Pointwise scores
        score_a = judge.score(q, ctx, pair["answer_a"])
        score_b = judge.score(q, ctx, pair["answer_b"])
        pointwise_winner = "A" if score_a["accuracy"] > score_b["accuracy"] else "B"

        # Pairwise comparison — pairwise_compare runs both orderings and returns a de-biased winner
        pairwise_result = pairwise_compare(q, ctx, pair["answer_a"], pair["answer_b"], model=judge.model)
        pairwise_winner = pairwise_result["winner"]

        if pairwise_winner != "tie" and pairwise_winner != pointwise_winner:
            inconsistencies.append({
                "question": q[:80],
                "pointwise_winner": pointwise_winner,
                "pairwise_winner": pairwise_winner,
                "score_a": score_a["accuracy"],
                "score_b": score_b["accuracy"],
            })

    inconsistency_rate = len(inconsistencies) / total
    return {
        "inconsistency_rate": round(inconsistency_rate, 3),
        "inconsistent_cases": inconsistencies[:5],
        "verdict": "PROTOCOL_MISMATCH" if inconsistency_rate > 0.15 else "CONSISTENT",
    }
```

A high inconsistency rate (>15%) signals that pairwise and pointwise are measuring different constructs — usually because the rubric dimensions used for pointwise do not map cleanly to the holistic judgment made in pairwise. Resolve it by aligning the pairwise rubric with the pointwise dimensions, or by choosing one protocol for each use case: pairwise for version comparison, pointwise for absolute release gates.

> **Reference:** TrustJudge, ICLR 2026 — [OpenReview](https://openreview.net/forum?id=4uPyOCeN6U), [arXiv:2509.21117](https://arxiv.org/abs/2509.21117)

---

## Tool Reference

### deepeval
```bash
pip install deepeval
```
```python
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase
from deepeval import assert_test

# GEval applies a natural-language rubric via LLM judge
accuracy_metric = GEval(
    name="Accuracy",
    criteria="Does the actual output accurately reflect the information in the context?",
    evaluation_steps=[
        "Check if all factual claims are supported by the context",
        "Check for any contradictions between the output and the context",
    ],
    threshold=0.7,
)
test_case = LLMTestCase(
    input="Does my plan cover PT?",
    actual_output="Your plan covers unlimited PT.",
    retrieval_context=["20 PT visits per plan year."],
)
assert_test(test_case, [accuracy_metric])
```

### deepeval DAG metric (2025)

deepeval introduced a **Directed Acyclic Graph (DAG) metric** that lets you compose evaluation logic as a decision tree of sub-criteria. Each node is a predicate; the graph determines which checks run and how their results are aggregated. This is useful when the evaluation path itself depends on the answer (e.g., "if the answer claims a specific number, verify it; otherwise evaluate tone only"):

```python
from deepeval.metrics.dag import (
    DAGMetric, TaskNode, BinaryJudgementNode, NonBinaryJudgementNode, VerdictNode
)

# Example: evaluate customer support response quality
root = TaskNode(
    criteria="Extract the main topic of the response",
    children=[
        BinaryJudgementNode(
            criteria="Is the response on-topic?",
            children_if_true=[
                NonBinaryJudgementNode(
                    criteria="Rate the helpfulness from 1–5",
                    child=VerdictNode(rubric={5: True, 4: True, 3: False, 2: False, 1: False}),
                )
            ],
            children_if_false=[VerdictNode(verdict=False, reason="Off-topic")],
        )
    ],
)
dag_metric = DAGMetric(name="Support Quality", dag=root, threshold=0.7)
```

> **Documentation:** https://docs.confident-ai.com/docs/metrics-dag

### litellm
```bash
pip install litellm
```
Single interface for OpenAI, Anthropic, Cohere, and 100+ models. Enables multi-judge setups and easy model switching for cost optimization. As of April 2026, relevant judge models available via litellm include: `gpt-4o`, `gpt-4.1`, `gpt-4.1-mini`, `o4-mini` (OpenAI); `claude-sonnet-4-5`, `claude-opus-4-5` (Anthropic); `gemini/gemini-2.5-pro` (Google).

---

## References

- Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (2023) — https://arxiv.org/abs/2306.05685
- "Large Language Models are not Robust Multiple Choice Selectors" (position bias) — https://arxiv.org/abs/2309.03882
- "Are LLMs Good Evaluators?" (calibration study) — https://arxiv.org/abs/2305.14658
- DeepEval GEval metric documentation — https://docs.confident-ai.com/docs/metrics-llm-evals
- Braintrust scoring documentation — https://www.braintrust.dev/docs/guides/evals
