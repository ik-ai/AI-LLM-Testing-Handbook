# 006 — Prompt Testing and Regression

> **Prerequisites:** [002 — Evaluation Methods](002_evaluation_methods.md), [004 — Golden Datasets](004_golden_datasets.md)
> **Key Tools:** `promptfoo`, `deepeval`, `sentence-transformers`, `scipy`

---

## Table of contents

- [Overview](#overview)
- [Core Concepts](#core-concepts)
  - [Why Prompts Fail](#why-prompts-fail)
  - [The Baseline Imperative](#the-baseline-imperative)
  - [Differential Testing Architecture](#differential-testing-architecture)
- [Techniques and Patterns](#techniques-and-patterns)
  - [Establishing a Baseline](#establishing-a-baseline)
  - [Differential Comparison](#differential-comparison)
  - [Sensitivity Analysis: Finding Vulnerable Input Patterns](#sensitivity-analysis-finding-vulnerable-input-patterns)
  - [Promptfoo for Side-by-Side Comparison](#promptfoo-for-side-by-side-comparison)
  - [Versioning Prompts](#versioning-prompts)
- [Practical Workflows](#practical-workflows)
  - [Pre-Change Checklist](#pre-change-checklist)
  - [CI Integration as a PR Check](#ci-integration-as-a-pr-check)
- [Common Pitfalls](#common-pitfalls)
  - [Pitfall 1: Testing on the Cases You Wrote the Prompt For](#pitfall-1-testing-on-the-cases-you-wrote-the-prompt-for)
  - [Pitfall 2: No Statistical Testing on Score Changes](#pitfall-2-no-statistical-testing-on-score-changes)
  - [Pitfall 3: Treating All Regressions Equally](#pitfall-3-treating-all-regressions-equally)
  - [Pitfall 4: Not Locking the Model Version During Regression Testing](#pitfall-4-not-locking-the-model-version-during-regression-testing)
- [Advanced Techniques](#advanced-techniques)
  - [Prompt Sensitivity Scoring](#prompt-sensitivity-scoring)
- [Tool Reference](#tool-reference)
  - [promptfoo](#promptfoo)
  - [deepeval for pytest integration](#deepeval-for-pytest-integration)
- [References](#references)

---

## Overview

Prompt changes are the most frequent source of quality regressions in deployed AI systems. Unlike code changes that go through PRs, diffs, and reviews, prompt changes often happen quickly and informally — a marketing request, a tone adjustment, a compliance addition. Without a systematic regression framework, every prompt change is a gamble.

This file covers the complete prompt regression discipline: establishing measurable baselines, running differential tests, sensitivity analysis (which inputs are most vulnerable), A/B evaluation methodology, versioning strategy, and CI integration. The goal is to make prompt changes as safe and measurable as code changes.

---

## Core Concepts

### Why Prompts Fail

Prompt changes cause regressions through four mechanisms:

**1. Constraint introduction** — Adding a new instruction makes the model focus on it at the expense of others.
```
Before: "Answer clearly and completely."
After: "Answer clearly, completely, and always mention the member's plan tier."
Effect: Model over-emphasizes plan tier in all answers, sometimes at the expense of accuracy.
```

**2. Instruction conflict** — Two prompt instructions that seem compatible conflict in edge cases.
```
"Be concise." + "Always provide the source for each claim." 
→ Conciseness pressure causes the model to omit some citations.
```

**3. Distributional shift** — The new prompt performs well on the cases you tested but worse on the long tail.
```
Tested on: 10 benefit inquiry samples
Regressed on: Complex multi-plan scenarios not in the test set
```

**4. Silent model interaction** — The same prompt interacts differently with different model versions or temperature settings.

### The Baseline Imperative

The single most important practice in prompt testing: **always record a baseline before making any change.** Without a recorded baseline, you cannot measure regression — you can only compare to memory.

Baseline = evaluation run on the current golden dataset with the current prompt, with all scores persisted to a file.

### Differential Testing Architecture

```
Golden Dataset (N cases)
         │
         ├──────────────────────┐
         ▼                      ▼
   Prompt v_current        Prompt v_candidate
         │                      │
         ▼                      ▼
   Model calls             Model calls
   (same model,            (same model,
    same cases)             same cases)
         │                      │
         ▼                      ▼
   Outputs A            Outputs B
         │                      │
         └──────────┬───────────┘
                    ▼
          Evaluation (per case):
          - Embedding similarity to reference
          - Rubric scores per dimension
          - LLM judge pairwise comparison
                    │
                    ▼
          Comparison report:
          - Score deltas per dimension per intent
          - Cases where B > A vs. B < A
          - Statistical significance of differences
```

---

## Techniques and Patterns

### Establishing a Baseline

```python
# src/regression/baseline.py
import json
from datetime import datetime
from pathlib import Path
from src.clients.model_client import ModelClient
from src.evaluators.pipeline import EvaluationPipeline
from src.data.golden_case import load_dataset

def record_baseline(
    dataset_path: str,
    prompt_version: str,
    model_version: str,
    output_dir: str = "baselines",
) -> str:
    """Run evaluation and persist results as a baseline for future comparisons."""
    cases = load_dataset(dataset_path)
    client = ModelClient(prompt_version=prompt_version, model_version=model_version)
    pipeline = EvaluationPipeline.from_config("configs/eval_config.yaml")

    results = []
    for case in cases:
        output = client.invoke(case.input, context=case.context)
        eval_result = pipeline.evaluate(output, case.model_dump())
        results.append({
            "case_id": case.id,
            "intent": case.intent,
            "risk_tier": case.risk_tier,
            "embedding_score": eval_result.embedding_score,
            "judge_scores": eval_result.judge_scores,
            "overall_pass": eval_result.overall_pass,
            "flags": eval_result.flags,
        })

    baseline = {
        "timestamp": datetime.utcnow().isoformat(),
        "prompt_version": prompt_version,
        "model_version": model_version,
        "dataset_path": dataset_path,
        "n_cases": len(cases),
        "results": results,
        "summary": _summarize(results),
    }

    path = Path(output_dir) / f"baseline_{prompt_version}_{model_version}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline, indent=2))
    print(f"Baseline recorded: {path}")
    return str(path)

def _summarize(results: list[dict]) -> dict:
    total = len(results)
    passed = sum(1 for r in results if r["overall_pass"])
    by_intent = {}
    for r in results:
        by_intent.setdefault(r["intent"], {"pass": 0, "total": 0})
        by_intent[r["intent"]]["total"] += 1
        if r["overall_pass"]:
            by_intent[r["intent"]]["pass"] += 1
    return {
        "overall_pass_rate": passed / total,
        "by_intent_pass_rate": {
            intent: data["pass"] / data["total"]
            for intent, data in by_intent.items()
        },
    }
```

### Differential Comparison

```python
# src/regression/differential.py
import json
from scipy.stats import wilcoxon

def compare_to_baseline(
    baseline_path: str,
    candidate_results: list[dict],  # Same format as baseline["results"]
) -> dict:
    with open(baseline_path) as f:
        baseline = json.load(f)

    baseline_by_id = {r["case_id"]: r for r in baseline["results"]}
    regressions = []
    improvements = []
    embedding_deltas = []
    accuracy_deltas = []

    for candidate in candidate_results:
        case_id = candidate["case_id"]
        base = baseline_by_id.get(case_id)
        if not base:
            continue

        # Embedding score delta
        base_emb = base.get("embedding_score") or 0.0
        cand_emb = candidate.get("embedding_score") or 0.0
        emb_delta = cand_emb - base_emb
        embedding_deltas.append(emb_delta)

        # Accuracy dimension delta (if LLM judge was run)
        base_acc = (base.get("judge_scores") or {}).get("accuracy", None)
        cand_acc = (candidate.get("judge_scores") or {}).get("accuracy", None)
        if base_acc is not None and cand_acc is not None:
            accuracy_deltas.append(cand_acc - base_acc)

        # Pass/fail transition
        was_passing = base["overall_pass"]
        now_passing = candidate["overall_pass"]
        if was_passing and not now_passing:
            regressions.append({
                "case_id": case_id,
                "intent": candidate["intent"],
                "risk_tier": candidate["risk_tier"],
                "base_embed": round(base_emb, 3),
                "cand_embed": round(cand_emb, 3),
                "flags": candidate["flags"],
            })
        elif not was_passing and now_passing:
            improvements.append(case_id)

    # Statistical test on embedding score changes
    stat_result = {}
    if len(embedding_deltas) >= 10:
        try:
            stat, p_val = wilcoxon([d + 1e-9 for d in embedding_deltas])  # Wilcoxon requires non-zero
            stat_result = {
                "wilcoxon_stat": round(stat, 4),
                "p_value": round(p_val, 6),
                "statistically_significant_change": p_val < 0.05,
                "direction": "improvement" if sum(embedding_deltas) > 0 else "regression",
            }
        except Exception:
            pass

    p0_regressions = [r for r in regressions if r["risk_tier"] == "P0"]
    return {
        "release_blocked": len(p0_regressions) > 0,
        "p0_regressions": p0_regressions,
        "total_regressions": len(regressions),
        "total_improvements": len(improvements),
        "all_regressions": regressions,
        "avg_embedding_delta": round(sum(embedding_deltas) / max(len(embedding_deltas), 1), 4),
        "statistical_test": stat_result,
        "recommendation": (
            "BLOCKED: P0 regressions detected." if p0_regressions
            else "MONITOR: Regressions detected (no P0)." if regressions
            else "APPROVED: No regressions detected."
        ),
    }
```

### Sensitivity Analysis: Finding Vulnerable Input Patterns

Some prompt changes are universally better. Others improve common cases while degrading rare ones. Sensitivity analysis finds the vulnerable inputs:

```python
# src/regression/sensitivity.py
from itertools import product

def analyze_sensitivity(
    client,
    evaluator,
    base_input: str,
    context: str,
    variations: dict[str, list[str]],
    n_runs: int = 3,
) -> dict:
    """
    Test multiple input variations to find which patterns are most sensitive
    to the prompt under test.

    variations = {
        "phrasing": ["formal query", "casual query", "abbreviated"],
        "complexity": ["simple", "with conditions", "with multiple intents"],
    }
    """
    results = []
    from itertools import product as iterproduct

    for combo in iterproduct(*variations.values()):
        variation_labels = dict(zip(variations.keys(), combo))
        run_scores = []

        for _ in range(n_runs):
            # Apply variation transformations to the base input
            # In practice, this might involve a reformulation function
            run_output = client.invoke(base_input, context=context)
            score = evaluator.run_embedding_check(run_output, context)
            run_scores.append(score)

        results.append({
            "variation": variation_labels,
            "mean_score": sum(run_scores) / len(run_scores),
            "min_score": min(run_scores),
            "score_variance": max(run_scores) - min(run_scores),
        })

    results.sort(key=lambda r: r["mean_score"])
    return {
        "most_vulnerable": results[:3],
        "most_stable": results[-3:],
        "high_variance": [r for r in results if r["score_variance"] > 0.10],
    }
```

### Promptfoo for Side-by-Side Comparison

For straightforward prompt A/B comparison, `promptfoo` provides a CLI with a rich HTML report:

```python
# configs/promptfoo_regression.py
"""Generate a promptfoo config from golden dataset for prompt regression testing."""
import json
import yaml

def generate_promptfoo_config(
    dataset_path: str,
    prompt_v_current: str,
    prompt_v_candidate: str,
    output_path: str = "configs/promptfoo_regression.yaml",
) -> None:
    with open(dataset_path) as f:
        cases = [json.loads(line) for line in f if line.strip()]

    config = {
        "prompts": [
            {"id": "current", "file": prompt_v_current},
            {"id": "candidate", "file": prompt_v_candidate},
        ],
        "providers": [
            {
                "id": "openai:gpt-4o",
                "config": {"temperature": 0},
            }
        ],
        "tests": [
            {
                "vars": {
                    "input": case["input"],
                    "context": case.get("context", ""),
                },
                "assert": [
                    {
                        "type": "llm-rubric",
                        "value": case["expected_behavior"],
                    },
                    {
                        "type": "similar",
                        "value": case["expected_behavior"],
                        "threshold": 0.78,
                    },
                ],
            }
            for case in cases
        ],
    }

    with open(output_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"Promptfoo config written to {output_path}")
    print(f"Run: npx promptfoo eval --config {output_path} --output reports/regression.html")
```

### Versioning Prompts

Prompts must be version-controlled like code. Recommended layout:

```
prompts/
├── system/
│   ├── v1.0.txt           # Original system prompt
│   ├── v1.1.txt           # Tone adjustment (PR #142)
│   ├── v1.2.txt           # Added compliance disclaimer (ticket QA-88)
│   └── current -> v1.2.txt
├── user_template/
│   ├── v1.0.txt
│   └── current -> v1.0.txt
└── CHANGELOG.md           # Human-readable change log
```

`CHANGELOG.md` entry format:
```markdown
## v1.2 (2025-03-15)
**Reason:** Legal team required explicit disclaimer about not providing legal advice.
**Change:** Added to end of system prompt: "This information does not constitute legal advice."
**Baseline before change:** baselines/baseline_v1.1_gpt-4o-2024-11-20.json
**Regression result:** 0 P0 regressions; overall pass rate unchanged at 94.1%.
**Approver:** @qalead
```

---

## Practical Workflows

### Pre-Change Checklist

Before touching any prompt:

```
□ Pull the current baseline (or create one if it doesn't exist)
□ Record the current version tag
□ Document the reason for the change
□ Identify which intents or use cases might be affected
□ Make the change in a new prompt version file
□ Run differential evaluation against the baseline
□ Check: any P0 regressions? → Block if yes
□ Check: any P1 regressions? → Requires sign-off if yes
□ Update CHANGELOG.md with the new version entry
□ Record a new baseline with the new prompt version
```

### CI Integration as a PR Check

```python
# scripts/ci_prompt_regression.py
"""
Run this in CI when a prompt file changes.
Exits with code 1 if P0 regressions are detected.
"""
import sys
import json
from pathlib import Path
from src.regression.baseline import record_baseline
from src.regression.differential import compare_to_baseline
from src.clients.model_client import ModelClient
from src.evaluators.pipeline import EvaluationPipeline
from src.data.golden_case import load_dataset

BASELINE_PATH = "baselines/baseline_current.json"
DATASET_PATH = "data/golden/current/core.jsonl"

def main():
    # Find the current baseline
    if not Path(BASELINE_PATH).exists():
        print("No baseline found. Recording baseline for current prompt...")
        record_baseline(DATASET_PATH, "current", "gpt-4o", "baselines")
        print("Baseline recorded. No comparison possible — baseline established.")
        sys.exit(0)

    # Run candidate evaluation (PR branch prompt)
    candidate_prompt_version = "candidate"  # from PR
    cases = load_dataset(DATASET_PATH)
    client = ModelClient(prompt_version=candidate_prompt_version)
    pipeline = EvaluationPipeline.from_config("configs/eval_config.yaml")

    candidate_results = []
    for case in cases:
        output = client.invoke(case.input, context=case.context)
        result = pipeline.evaluate(output, case.model_dump())
        candidate_results.append({
            "case_id": case.id,
            "intent": case.intent,
            "risk_tier": case.risk_tier,
            "embedding_score": result.embedding_score,
            "judge_scores": result.judge_scores,
            "overall_pass": result.overall_pass,
            "flags": result.flags,
        })

    comparison = compare_to_baseline(BASELINE_PATH, candidate_results)
    print(json.dumps(comparison, indent=2))

    if comparison["release_blocked"]:
        print(f"\nCI FAILED: {len(comparison['p0_regressions'])} P0 regression(s) detected.")
        for reg in comparison["p0_regressions"]:
            print(f"  - Case {reg['case_id']} ({reg['intent']}): flags={reg['flags']}")
        sys.exit(1)
    else:
        print(f"\nCI PASSED: {comparison['recommendation']}")
        sys.exit(0)

if __name__ == "__main__":
    main()
```

---

## Common Pitfalls

### Pitfall 1: Testing on the Cases You Wrote the Prompt For
If you improved the prompt specifically for 10 test cases and then evaluate only those 10 cases, you will see improvement. The regression is in the other 490 cases you did not test. Always evaluate against the full golden dataset, not just the cases that motivated the change.

### Pitfall 2: No Statistical Testing on Score Changes
"The average embedding score went from 0.84 to 0.86" could be real improvement or noise, depending on sample size. With N=50, this delta is almost certainly noise. With N=500, it is likely real. Always apply a statistical test when comparing aggregate scores.

### Pitfall 3: Treating All Regressions Equally
A drop in embedding similarity on 5 P2 "conciseness" cases is not the same as a drop in accuracy on 1 P0 benefits case. Risk tier must gate the decision, not the aggregate regression count.

### Pitfall 4: Not Locking the Model Version During Regression Testing
If the model version is floating (e.g., `gpt-4o` without a date suffix), a provider model update between the baseline run and the candidate run will contaminate the comparison. Always pin the model version for regression testing:

```python
# Use: openai:gpt-4o-2024-11-20 (date-versioned)
# Not: openai:gpt-4o (floating alias)
```

---

## Advanced Techniques

### Prompt Sensitivity Scoring

Measure how sensitive each golden case is to prompt variation by running it with N different prompt phrasings and computing score variance:

```python
import numpy as np

def compute_case_sensitivity(
    case_id: str,
    input_text: str,
    context: str,
    prompt_variants: list[str],
    client_factory,
    evaluator,
) -> dict:
    scores = []
    for prompt in prompt_variants:
        client = client_factory(prompt=prompt)
        output = client.invoke(input_text, context=context)
        score = evaluator.run_embedding_check(output, context)
        scores.append(score)

    return {
        "case_id": case_id,
        "mean_score": np.mean(scores),
        "std_score": np.std(scores),
        "min_score": np.min(scores),
        "max_score": np.max(scores),
        "is_sensitive": np.std(scores) > 0.10,  # > 0.10 stdev = sensitive to prompt wording
    }
```

High-sensitivity cases are the first places to look when a prompt change causes unexpected regressions. Maintaining a sensitivity map of your golden dataset tells you which tests to watch most carefully after any prompt change.

---

## Tool Reference

### promptfoo
```bash
npm install -g promptfoo
# or use npx without global install:
npx promptfoo eval --config configs/promptfoo_regression.yaml --output reports/regression.html
```
Produces an HTML report with side-by-side results, per-case pass/fail, and score comparisons.

### deepeval for pytest integration
```bash
pip install deepeval
```
```python
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric, GEval

metric = GEval(name="Regression Check", criteria="Does the output match the expected behavior?", threshold=0.7)
test_case = LLMTestCase(input="...", actual_output="...", expected_output="...")
assert_test(test_case, [metric])
```

---

## References

- Promptfoo documentation — https://www.promptfoo.dev/docs/
- "Prompt Engineering Guide" — https://www.promptingguide.ai/
- "PromptBench: Towards Evaluating the Robustness of LLMs on Adversarial Prompts" — https://arxiv.org/abs/2306.04528
- "Automatic Prompt Optimization with Gradient Descent and Beam Search" — https://arxiv.org/abs/2305.03495
