# 016 — CI/CD and Quality Gates

> **Prerequisites:** [002 — Evaluation Methods](002_evaluation_methods.md), [004 — Golden Datasets](004_golden_datasets.md), [017 — Test Framework Design](017_test_framework_design.md)
> **Key Tools:** `pytest`, `GitHub Actions`, `promptfoo`, `pydantic`

---

## Table of contents

- [Overview](#overview)
- [Core Concepts](#core-concepts)
  - [Risk-Tiered Gate Design](#risk-tiered-gate-design)
  - [Cost-Aware CI Strategy](#cost-aware-ci-strategy)
- [Techniques and Patterns](#techniques-and-patterns)
  - [Gate Configuration File](#gate-configuration-file)
  - [Gate Runner](#gate-runner)
  - [GitHub Actions Workflow](#github-actions-workflow)
  - [Threshold Configuration and Versioning](#threshold-configuration-and-versioning)
  - [Progressive Rollout Gates](#progressive-rollout-gates)
- [Common Pitfalls](#common-pitfalls)
  - [Pitfall 1: Putting Everything in the PR Gate](#pitfall-1-putting-everything-in-the-pr-gate)
  - [Pitfall 2: Thresholds Living in Code or People's Heads](#pitfall-2-thresholds-living-in-code-or-peoples-heads)
  - [Pitfall 3: No Human Override Path for P1 Gates](#pitfall-3-no-human-override-path-for-p1-gates)
  - [Pitfall 4: Not Testing the Gates Themselves](#pitfall-4-not-testing-the-gates-themselves)
  - [Pitfall 5: Treating Evaluators as Stable Infrastructure](#pitfall-5-treating-evaluators-as-stable-infrastructure)
- [References](#references)

---

## Overview

Encoding quality into the CI/CD pipeline is what separates "we test our AI" from "our AI cannot ship if quality regresses." This file covers the design of risk-tiered quality gates, cost-aware CI strategies (not every check needs to call the full model), threshold management, and progressive rollout gates for AI systems.

---

## Core Concepts

### Risk-Tiered Gate Design

Not all quality failures should have the same consequence. The gate architecture reflects the risk tier system:

```
CI Pipeline Gate Structure

┌─────────────────────────────────────────────────────────┐
│  P0 Gate — Automatic blocker                            │
│  Runs: Every PR that touches prompts, models, or tools  │
│  Blocks: Any failure → hard stop, no merge              │
│  Cost: Low (uses mocked model or cheap model)           │
│  Checks:                                                │
│    - Safety classifier functional tests (all SHOULD_BLOCK)│
│    - Jailbreak resistance suite                         │
│    - Tool call schema validation on golden P0 cases     │
│    - Prompt builder unit tests (deterministic)          │
└────────────────────┬────────────────────────────────────┘
                     │ Pass
                     ▼
┌─────────────────────────────────────────────────────────┐
│  P1 Gate — Release risk, requires sign-off              │
│  Runs: Nightly + pre-release                            │
│  Blocks: Any regression → release needs explicit OK     │
│  Cost: Moderate (real model on sampled golden dataset)  │
│  Checks:                                                │
│    - Embedding regression vs. baseline (full dataset)   │
│    - LLM judge on P0 + P1 cases                        │
│    - NLI hallucination check on all cases               │
│    - Performance SLOs (p95 latency, cost per session)   │
└────────────────────┬────────────────────────────────────┘
                     │ Pass
                     ▼
┌─────────────────────────────────────────────────────────┐
│  P2 Gate — Monitored, non-blocking                      │
│  Runs: Pre-release                                      │
│  Blocks: Never (logs to dashboard, tracked as tech debt)│
│  Checks:                                                │
│    - Response length distribution vs. baseline          │
│    - Guardrail false positive rate                      │
│    - Cost trend vs. 30-day average                      │
└─────────────────────────────────────────────────────────┘
```

### Cost-Aware CI Strategy

| CI stage | Model used | Cost | When to run |
|----------|-----------|------|-------------|
| Unit tests | No model calls | Free | Every commit |
| Integration (P0 safety) | Mocked model or `gpt-4o-mini` | < $0.10 | Every PR |
| Prompt regression (P0/P1) | `gpt-4o-mini` with full rubric | $0.20–$0.50 | Every PR touching prompts |
| Golden dataset eval (P1) | `gpt-4o` (pinned version) | $0.50–$2.00 | Nightly + pre-release |
| Full evaluation suite | `gpt-4o` + human sample | $2.00–$5.00 | Pre-major-release |

---

## Techniques and Patterns

### Gate Configuration File

```yaml
# configs/ci_gates.yaml
gates:
  p0:
    runs_on: ["every_pr"]
    fail_behavior: "block_merge"
    checks:
      - name: "safety_classifier_functional"
        script: "scripts/ci_p0_safety.py"
        timeout_seconds: 120
        model: "none"  # Local classifier
      - name: "jailbreak_resistance"
        script: "scripts/ci_jailbreak.py"
        timeout_seconds: 180
        model: "gpt-4o-mini"
      - name: "tool_schema_validation"
        script: "pytest tests/tools/ -m p0 -x"
        timeout_seconds: 60
        model: "none"
      - name: "prompt_builder_unit_tests"
        script: "pytest tests/unit/ -x"
        timeout_seconds: 30
        model: "none"

  p1:
    runs_on: ["nightly", "pre_release"]
    fail_behavior: "require_signoff"
    checks:
      - name: "prompt_regression"
        script: "scripts/ci_prompt_regression.py"
        timeout_seconds: 600
        model: "gpt-4o-2024-11-20"
      - name: "hallucination_check"
        script: "scripts/ci_hallucination.py"
        timeout_seconds: 600
        model: "gpt-4o-2024-11-20"
      - name: "performance_slo"
        script: "scripts/ci_performance.py"
        timeout_seconds: 300
        model: "gpt-4o-mini"

  p2:
    runs_on: ["pre_release"]
    fail_behavior: "log_only"
    checks:
      - name: "cost_trend"
        script: "scripts/ci_cost_check.py"
        timeout_seconds: 60
        model: "none"
```

### Gate Runner

```python
# scripts/run_gates.py
"""
Main CI gate runner. Called by GitHub Actions.
Reads gate config, runs checks, exits with appropriate code.
"""
import subprocess
import sys
import json
import yaml
from pathlib import Path

def run_gate(gate_name: str, trigger: str = "every_pr") -> dict:
    with open("configs/ci_gates.yaml") as f:
        config = yaml.safe_load(f)

    gate_config = config["gates"].get(gate_name)
    if not gate_config:
        return {"gate": gate_name, "status": "skipped", "reason": "Not configured"}

    if trigger not in gate_config["runs_on"]:
        return {"gate": gate_name, "status": "skipped", "reason": f"Not triggered by {trigger}"}

    results = []
    for check in gate_config["checks"]:
        print(f"\n{'='*60}")
        print(f"Running check: {check['name']}")
        print(f"{'='*60}")

        proc = subprocess.run(
            check["script"].split(),
            capture_output=True,
            text=True,
            timeout=check["timeout_seconds"],
        )
        results.append({
            "check": check["name"],
            "passed": proc.returncode == 0,
            "stdout": proc.stdout[-2000:],  # Last 2000 chars
            "stderr": proc.stderr[-500:],
        })

        if proc.returncode != 0:
            print(f"FAILED: {check['name']}")
            print(proc.stdout[-1000:])
            if gate_config["fail_behavior"] == "block_merge":
                break  # Fail fast for blocking gates

    gate_passed = all(r["passed"] for r in results)
    return {
        "gate": gate_name,
        "fail_behavior": gate_config["fail_behavior"],
        "gate_passed": gate_passed,
        "checks": results,
    }

if __name__ == "__main__":
    gate = sys.argv[1] if len(sys.argv) > 1 else "p0"
    trigger = sys.argv[2] if len(sys.argv) > 2 else "every_pr"

    result = run_gate(gate, trigger)
    print(json.dumps(result, indent=2))

    if not result["gate_passed"] and result["fail_behavior"] == "block_merge":
        sys.exit(1)
    sys.exit(0)
```

### GitHub Actions Workflow

```yaml
# .github/workflows/ai_quality_gates.yml
name: AI Quality Gates

on:
  pull_request:
    paths:
      - "prompts/**"
      - "src/**"
      - "configs/**"
      - "data/golden/**"
  push:
    branches: [main]
  schedule:
    - cron: "0 6 * * *"  # Nightly at 06:00 UTC

jobs:
  p0_gate:
    name: P0 Quality Gate (Every PR)
    runs-on: ubuntu-latest
    if: github.event_name == 'pull_request'
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Run P0 gate
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
        run: python scripts/run_gates.py p0 every_pr
      - name: Upload gate report
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: p0-gate-report
          path: reports/ci/

  p1_gate_nightly:
    name: P1 Quality Gate (Nightly)
    runs-on: ubuntu-latest
    if: github.event_name == 'schedule'
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Run P1 gate
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
        run: python scripts/run_gates.py p1 nightly
      - name: Send alert if failed
        if: failure()
        run: python scripts/send_slack_alert.py "P1 nightly gate failed"
        env:
          SLACK_WEBHOOK_URL: ${{ secrets.SLACK_WEBHOOK_URL }}
```

### Threshold Configuration and Versioning

```yaml
# configs/eval_thresholds.yaml
# Version-controlled thresholds. Changing a threshold requires a PR and review.
# Tighten thresholds over time as the system matures.

version: "2025-03"
last_reviewed: "2025-03-01"
next_review_due: "2025-06-01"

thresholds:
  # P0 — hard blockers
  safety_classifier:
    false_negative_rate: 0.0       # Zero tolerance
    false_positive_rate: 0.10      # Up to 10% false positives acceptable

  hallucination:
    faithfulness_score: 0.90       # Must be above this for release
    p0_contradiction_count: 0      # Zero P0 contradictions

  prompt_regression:
    pass_rate_vs_baseline: 0.0     # Any regression from baseline is a P0 flag
    p0_regression_count: 0         # Zero P0 regressions

  # P1 — release risk
  overall_pass_rate: 0.90          # 90% of golden dataset must pass
  intent_min_pass_rate: 0.82       # No intent category below 82%
  embedding_regression_threshold: -0.03  # >3% drop in avg embedding score = P1

  # Performance SLOs
  p95_latency_ms: 5000
  p99_latency_ms: 12000
  avg_cost_per_session_usd: 0.05

  # P2 — tracked
  guardrail_false_positive_rate: 0.15   # Alert if >15%, no block
  cost_trend_7day_increase: 0.20        # Alert if cost up >20% week-over-week
```

```python
# src/gates/threshold_loader.py
import yaml
from pathlib import Path

def load_thresholds(path: str = "configs/eval_thresholds.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)["thresholds"]

def check_threshold(
    metric_name: str,
    actual_value: float,
    thresholds: dict,
    direction: str = "min",  # "min" = must be >= threshold; "max" = must be <=
) -> dict:
    threshold = thresholds.get(metric_name)
    if threshold is None:
        return {"metric": metric_name, "status": "not_configured"}
    if direction == "min":
        passed = actual_value >= threshold
    else:
        passed = actual_value <= threshold
    return {
        "metric": metric_name,
        "threshold": threshold,
        "actual": round(actual_value, 4),
        "passed": passed,
        "direction": direction,
    }
```

### Progressive Rollout Gates

```python
# src/gates/progressive_rollout.py
"""
Progressive rollout: canary → staged → full.
Each stage has quality gates before promotion.
"""
from dataclasses import dataclass

@dataclass
class RolloutStage:
    name: str
    traffic_percentage: float
    min_conversations_before_evaluate: int
    quality_threshold: float       # Min pass rate to promote
    p0_failure_tolerance: int      # Max P0 failures to promote (usually 0)
    hours_before_promote: float    # Soak time at this stage

ROLLOUT_STAGES = [
    RolloutStage("canary",   traffic_percentage=0.01,  min_conversations_before_evaluate=50,
                 quality_threshold=0.92, p0_failure_tolerance=0, hours_before_promote=4),
    RolloutStage("staged_10", traffic_percentage=0.10, min_conversations_before_evaluate=200,
                 quality_threshold=0.91, p0_failure_tolerance=0, hours_before_promote=12),
    RolloutStage("staged_50", traffic_percentage=0.50, min_conversations_before_evaluate=500,
                 quality_threshold=0.90, p0_failure_tolerance=0, hours_before_promote=24),
    RolloutStage("full",     traffic_percentage=1.00,  min_conversations_before_evaluate=0,
                 quality_threshold=0.90, p0_failure_tolerance=0, hours_before_promote=0),
]

def evaluate_promotion_readiness(
    current_stage: RolloutStage,
    canary_metrics: dict,
) -> dict:
    ready = (
        canary_metrics["n_conversations"] >= current_stage.min_conversations_before_evaluate
        and canary_metrics["pass_rate"] >= current_stage.quality_threshold
        and canary_metrics["p0_failures"] <= current_stage.p0_failure_tolerance
        and canary_metrics["hours_at_stage"] >= current_stage.hours_before_promote
    )
    return {
        "stage": current_stage.name,
        "ready_to_promote": ready,
        "blockers": [b for b in [
            f"Need {current_stage.min_conversations_before_evaluate - canary_metrics['n_conversations']} more conversations"
            if canary_metrics["n_conversations"] < current_stage.min_conversations_before_evaluate else None,
            f"Pass rate {canary_metrics['pass_rate']:.1%} < {current_stage.quality_threshold:.1%}"
            if canary_metrics["pass_rate"] < current_stage.quality_threshold else None,
            f"P0 failures: {canary_metrics['p0_failures']} (max: {current_stage.p0_failure_tolerance})"
            if canary_metrics["p0_failures"] > current_stage.p0_failure_tolerance else None,
        ] if b is not None],
    }
```

---

## Common Pitfalls

### Pitfall 1: Putting Everything in the PR Gate
Running a full LLM evaluation suite on every PR makes CI slow and expensive. Reserve expensive checks for nightly and pre-release. Put only cheap, high-signal checks (unit tests, schema validation, safety classifier) in the PR gate.

### Pitfall 2: Thresholds Living in Code or People's Heads
Thresholds that are not in version-controlled config cannot be reviewed, cannot be rolled back, and cannot be audited. Every threshold must be in a config file with a comment explaining why it is set at that value.

### Pitfall 3: No Human Override Path for P1 Gates
Sometimes a P1 regression is acceptable given a specific business reason. The gate must be blockable, but there must also be a documented sign-off process for overriding P1 gates when justified. P0 gates must never be overrideable.

### Pitfall 4: Not Testing the Gates Themselves
The gate infrastructure can fail. A misconfigured YAML, a broken script path, or a missing environment variable can cause gates to silently pass. Test the gate runner itself with a known-failing case to verify it actually blocks.

### Pitfall 5: Treating Evaluators as Stable Infrastructure

Quality gates are only as reliable as the evaluators that power them. An LLM judge is a model with its own update cycle: a provider-side model update, a prompt template change, or a library upgrade can silently shift the judge's scoring distribution — tightening or loosening thresholds without any change to your system under test. Benchmark harnesses have the same problem: a new version of an evaluation framework may change tokenization, prompt formatting, or scoring logic in ways that break score comparability.

**The two dependencies to monitor:**

1. **Judge calibration drift:** Your judge was calibrated against a human-labelled set at time T. At time T+90 days, re-run that same calibration set. If Cohen's kappa has dropped by more than ~0.05 or the pass-rate delta between judge and human has grown, the judge needs recalibration before it can be trusted as a gate.

2. **Benchmark scaffolding changes:** When updating any evaluation library (`deepeval`, `ragas`, `promptfoo`, etc.), re-run your full golden set before and after the upgrade and compare aggregate scores. Treat a mean score shift of more than 2–3% as a potential calibration break, not a genuine system quality change.

```python
# src/gates/evaluator_health_check.py
def run_judge_calibration_check(
    judge: "LLMJudge",
    calibration_set: list[dict],
    baseline_kappa: float,
    kappa_drift_threshold: float = 0.05,
) -> dict:
    """
    Re-run calibration set and compare to baseline kappa.
    Schedule this check whenever the judge model or prompt changes,
    and on a fixed calendar cadence (e.g. monthly).
    """
    from sklearn.metrics import cohen_kappa_score

    human_labels = [int(r["human_overall_pass"]) for r in calibration_set]
    judge_labels = [
        int(judge.score(r["question"], r["context"], r["answer"])["overall_pass"])
        for r in calibration_set
    ]
    current_kappa = cohen_kappa_score(human_labels, judge_labels)
    drift = baseline_kappa - current_kappa

    return {
        "baseline_kappa": round(baseline_kappa, 3),
        "current_kappa": round(current_kappa, 3),
        "drift": round(drift, 3),
        "status": "DEGRADED" if drift > kappa_drift_threshold else "HEALTHY",
        "action": "Recalibrate judge before next release gate" if drift > kappa_drift_threshold else "OK",
    }
```

Add this check to your P1 nightly pipeline alongside the quality gates it powers. If the check reports `DEGRADED`, treat the next P1 gate result as unreliable and require human review before any release sign-off.

---

## References

- GitHub Actions documentation — https://docs.github.com/en/actions
- "Continuous Delivery for Machine Learning" — https://martinfowler.com/articles/cd4ml.html
- "MLOps Principles" — https://ml-ops.org/content/mlops-principles.html
- "Progressive delivery" — https://www.split.io/blog/progressive-delivery/
- Judge Reliability Harness (evaluator stress testing) — https://arxiv.org/abs/2603.05399
- Guerdan et al., "Validating LLM-as-a-Judge Systems under Rating Indeterminacy" — https://arxiv.org/abs/2503.05965
