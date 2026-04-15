# 014 — Drift and Production Monitoring

> **Prerequisites:** [002 — Evaluation Methods](002_evaluation_methods.md), [004 — Golden Datasets](004_golden_datasets.md)
> **Key Tools:** `evidently`, `whylogs`, `scipy`, custom monitoring harnesses

---

## Table of contents

- [Overview](#overview)
- [Core Concepts](#core-concepts)
  - [Why Drift Is Unique to AI Systems](#why-drift-is-unique-to-ai-systems)
  - [Drift Signal Taxonomy](#drift-signal-taxonomy)
- [Techniques and Patterns](#techniques-and-patterns)
  - [Scheduled Re-Evaluation](#scheduled-re-evaluation)
  - [Distribution Monitoring with Evidently](#distribution-monitoring-with-evidently)
  - [PSI (Population Stability Index) for Intent Distribution](#psi-population-stability-index-for-intent-distribution)
  - [User Feedback Signals](#user-feedback-signals)
  - [Canary Evaluation](#canary-evaluation)
  - [Dataset Staleness Detection](#dataset-staleness-detection)
- [Practical Workflows](#practical-workflows)
  - [Drift Monitoring Dashboard Data Pipeline](#drift-monitoring-dashboard-data-pipeline)
- [Common Pitfalls](#common-pitfalls)
  - [Pitfall 1: Not Pinning the Model Version in Monitoring Runs](#pitfall-1-not-pinning-the-model-version-in-monitoring-runs)
  - [Pitfall 2: Treating a Single Bad Monitoring Run as Drift](#pitfall-2-treating-a-single-bad-monitoring-run-as-drift)
  - [Pitfall 3: Not Refreshing the Dataset After Drift Is Detected](#pitfall-3-not-refreshing-the-dataset-after-drift-is-detected)
  - [Pitfall 4: Using Only Feedback Signals (Without Evaluation)](#pitfall-4-using-only-feedback-signals-without-evaluation)
- [References](#references)

---

## Overview

Quality drift is a silent degradation that happens without any deployment. The underlying model gets silently updated by the provider. User behavior changes. Retrieved documents go stale. External APIs evolve. The world changes and the system's knowledge does not. Without active monitoring, these forces degrade a production AI system gradually until a user incident forces the team to look at data they should have been watching all along.

This file covers scheduled re-evaluation (running your golden dataset on a cadence), statistical distribution monitoring (KL-divergence, PSI), user feedback signals as quality proxies, canary evaluation for pre-deployment validation, and dataset staleness detection.

---

## Core Concepts

### Why Drift Is Unique to AI Systems

Traditional software systems produce the same output for the same input as long as the code and data do not change. AI systems can produce different outputs for the same input without any change to the codebase because:

1. **Provider model updates**: OpenAI's `gpt-4o` in January is not the same model as `gpt-4o` in June. Updates are often silent.
2. **Input distribution shift**: Users ask new types of questions, use new terminology, or come from new contexts.
3. **Data staleness**: The documents in the retrieval index become outdated as the world changes.
4. **Dependency drift**: Tool APIs, downstream services, and external data sources evolve independently.

The combination of these factors means that a system that passed every evaluation at launch can fail silently six months later without a single line of code changing.

### Drift Signal Taxonomy

```
Drift signals
├── Direct quality signals (most reliable)
│   ├── Scheduled golden dataset re-evaluation
│   ├── Sampled production evaluation (random N conversations/day)
│   └── User feedback (thumbs up/down, escalations, abandonments)
│
├── Proxy quality signals (faster, cheaper, less reliable)
│   ├── Retrieval similarity scores trending downward
│   ├── Response length distribution shifting
│   ├── Guardrail trigger rate changing
│   ├── Tool call failure rate increasing
│   └── Fallback/escalation rate increasing
│
└── Input distribution signals (leading indicators)
    ├── Intent distribution shifting vs. golden dataset baseline
    ├── Query complexity distribution changing
    └── New intents appearing that the system was not designed for
```

---

## Techniques and Patterns

### Scheduled Re-Evaluation

```python
# src/monitoring/scheduled_eval.py
"""
Run this as a scheduled job (weekly or after model updates).
Compares current quality against the recorded baseline.
"""
import json
from datetime import datetime
from pathlib import Path
from src.clients.model_client import ModelClient
from src.evaluators.pipeline import EvaluationPipeline
from src.data.golden_case import load_dataset

def run_scheduled_eval(
    dataset_path: str,
    model_version: str,
    prompt_version: str,
    baseline_path: str,
    output_dir: str = "reports/drift",
) -> dict:
    cases = load_dataset(dataset_path)
    client = ModelClient(model_version=model_version, prompt_version=prompt_version)
    pipeline = EvaluationPipeline.from_config("configs/eval_config.yaml")

    current_results = []
    for case in cases:
        output = client.invoke(case.input, context=case.context)
        result = pipeline.evaluate(output, case.model_dump())
        current_results.append({
            "case_id": case.id,
            "intent": case.intent,
            "risk_tier": case.risk_tier,
            "pass": result.overall_pass,
            "embedding_score": result.embedding_score,
        })

    # Compare against baseline
    with open(baseline_path) as f:
        baseline = json.load(f)

    baseline_by_id = {r["case_id"]: r for r in baseline["results"]}
    score_deltas = []
    for curr in current_results:
        base = baseline_by_id.get(curr["case_id"])
        if base and curr["embedding_score"] and base.get("embedding_score"):
            score_deltas.append(curr["embedding_score"] - base["embedding_score"])

    current_pass_rate = sum(r["pass"] for r in current_results) / len(current_results)
    baseline_pass_rate = baseline["summary"]["overall_pass_rate"]

    report = {
        "timestamp": datetime.utcnow().isoformat(),
        "model_version": model_version,
        "current_pass_rate": round(current_pass_rate, 3),
        "baseline_pass_rate": round(baseline_pass_rate, 3),
        "pass_rate_delta": round(current_pass_rate - baseline_pass_rate, 3),
        "avg_embedding_delta": round(sum(score_deltas) / max(len(score_deltas), 1), 4),
        "drift_detected": current_pass_rate < baseline_pass_rate - 0.02,  # >2% drop = drift
        "p0_failure_count": sum(
            1 for r in current_results
            if not r["pass"] and r["risk_tier"] == "P0"
        ),
    }

    out_path = Path(output_dir) / f"eval_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))

    if report["drift_detected"]:
        print(f"DRIFT ALERT: Pass rate dropped {abs(report['pass_rate_delta']):.1%}")
    return report
```

### Distribution Monitoring with Evidently

> **API version note:** Evidently 0.7 (April 2025) made a new default API. Import from `evidently` directly (not `evidently.future`). The old `column_mapping` / `ColumnMapping` pattern is replaced by `data_definition`. If you are pinned to `evidently==0.6.7` or earlier, the old imports still work. The code below targets v0.7+.

```python
# src/monitoring/distribution_monitor.py
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from evidently.descriptors import TextLength
from evidently import DataDefinition

def run_distribution_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numerical_features: list[str],
    categorical_features: list[str],
    output_path: str = "reports/drift/distribution_drift.html",
) -> dict:
    """
    Compare production metric distributions between reference and current period.

    reference_df columns: answer_length_tokens, faithfulness_score,
                           retrieval_similarity_score, intent_category, ...

    Requires: evidently >= 0.7 (v0.7 made this API the default).
    """
    data_definition = DataDefinition(
        numerical_columns=numerical_features,
        categorical_columns=categorical_features,
    )

    report = Report(metrics=[DataDriftPreset()])
    # run() mutates the report in-place and returns None; results are read from the report object
    report.run(
        reference_data=reference_df,
        current_data=current_df,
        data_definition=data_definition,
    )
    report.save_html(output_path)

    result_dict = report.as_dict()
    drifted_features = []
    for metric in result_dict.get("metrics", []):
        result = metric.get("result", {})
        if result.get("drift_detected"):
            drifted_features.append({
                "feature": result.get("column_name"),
                "p_value": result.get("p_value"),
                "drift_score": result.get("drift_score"),
            })

    return {
        "report_path": output_path,
        "total_features": len(numerical_features) + len(categorical_features),
        "drifted_features": drifted_features,
        "drift_detected": len(drifted_features) > 0,
    }
```

### PSI (Population Stability Index) for Intent Distribution

```python
# src/monitoring/psi.py
import numpy as np
from collections import Counter

def compute_psi(
    expected_counts: dict[str, int],
    actual_counts: dict[str, int],
) -> float:
    """
    PSI measures how much a distribution has shifted.
    PSI < 0.10: No significant change
    0.10 <= PSI < 0.25: Moderate change — investigate
    PSI >= 0.25: Significant change — action required
    """
    all_categories = set(list(expected_counts.keys()) + list(actual_counts.keys()))
    total_expected = sum(expected_counts.values())
    total_actual = sum(actual_counts.values())

    psi = 0.0
    for category in all_categories:
        expected_pct = max(expected_counts.get(category, 0) / total_expected, 1e-6)
        actual_pct = max(actual_counts.get(category, 0) / total_actual, 1e-6)
        psi += (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)

    return round(psi, 4)

def monitor_intent_distribution(
    golden_cases: list,
    production_logs: list[dict],  # [{intent: str}]
    alert_threshold: float = 0.25,
) -> dict:
    golden_counts = dict(Counter(c.intent for c in golden_cases))
    prod_counts = dict(Counter(log["intent"] for log in production_logs))

    psi = compute_psi(golden_counts, prod_counts)

    return {
        "psi": psi,
        "interpretation": (
            "No significant change" if psi < 0.10
            else "Moderate change — investigate" if psi < 0.25
            else "Significant change — dataset refresh required"
        ),
        "alert": psi >= alert_threshold,
        "golden_distribution": golden_counts,
        "production_distribution": prod_counts,
    }
```

### User Feedback Signals

```python
# src/monitoring/feedback_signals.py
import pandas as pd
from dataclasses import dataclass

@dataclass
class FeedbackMetrics:
    period_start: str
    period_end: str
    total_conversations: int
    thumbs_up_rate: float
    thumbs_down_rate: float
    escalation_rate: float
    abandonment_rate: float
    repeat_query_rate: float  # User rephrases same question = not satisfied

def compute_feedback_metrics(feedback_df: pd.DataFrame) -> FeedbackMetrics:
    """
    feedback_df columns: conversation_id, thumbs_up, thumbs_down,
                         escalated, abandoned, query_count (>1 = repeat query)
    """
    n = len(feedback_df)
    return FeedbackMetrics(
        period_start=str(feedback_df["timestamp"].min()),
        period_end=str(feedback_df["timestamp"].max()),
        total_conversations=n,
        thumbs_up_rate=feedback_df["thumbs_up"].sum() / n,
        thumbs_down_rate=feedback_df["thumbs_down"].sum() / n,
        escalation_rate=feedback_df["escalated"].sum() / n,
        abandonment_rate=feedback_df["abandoned"].sum() / n,
        repeat_query_rate=(feedback_df["query_count"] > 1).sum() / n,
    )

def detect_feedback_drift(
    baseline_metrics: FeedbackMetrics,
    current_metrics: FeedbackMetrics,
    alert_thresholds: dict,
) -> dict:
    """
    Compare current feedback metrics against baseline.
    Alert on significant changes in any signal.
    """
    alerts = []
    deltas = {
        "thumbs_down_rate": current_metrics.thumbs_down_rate - baseline_metrics.thumbs_down_rate,
        "escalation_rate": current_metrics.escalation_rate - baseline_metrics.escalation_rate,
        "abandonment_rate": current_metrics.abandonment_rate - baseline_metrics.abandonment_rate,
        "repeat_query_rate": current_metrics.repeat_query_rate - baseline_metrics.repeat_query_rate,
    }

    for metric, delta in deltas.items():
        threshold = alert_thresholds.get(metric, 0.05)
        if delta > threshold:
            alerts.append(f"{metric} increased by {delta:.1%} (threshold: {threshold:.1%})")

    return {
        "alerts": alerts,
        "deltas": {k: round(v, 4) for k, v in deltas.items()},
        "drift_detected": len(alerts) > 0,
    }
```

### Canary Evaluation

Deploy a change to a small traffic slice and run real-time quality evaluation before promoting to full traffic:

```python
# src/monitoring/canary_evaluator.py
"""
Canary evaluation: compare quality between control (current) and canary (candidate) traffic slices.
"""
import asyncio
from dataclasses import dataclass
from src.evaluators.pipeline import EvaluationPipeline

@dataclass
class CanaryMetrics:
    slice_name: str  # "control" or "canary"
    n_conversations: int
    avg_quality_score: float
    p0_failure_count: int
    thumbs_down_rate: float

def compare_canary_to_control(
    control_metrics: CanaryMetrics,
    canary_metrics: CanaryMetrics,
    quality_degradation_threshold: float = 0.02,
) -> dict:
    quality_delta = canary_metrics.avg_quality_score - control_metrics.avg_quality_score
    promote = (
        quality_delta >= -quality_degradation_threshold
        and canary_metrics.p0_failure_count == 0
    )
    return {
        "promote": promote,
        "quality_delta": round(quality_delta, 3),
        "canary_p0_failures": canary_metrics.p0_failure_count,
        "thumbs_down_delta": round(
            canary_metrics.thumbs_down_rate - control_metrics.thumbs_down_rate, 3
        ),
        "recommendation": (
            "Promote to full traffic" if promote
            else f"Hold canary: quality_delta={quality_delta:.3f}, p0_failures={canary_metrics.p0_failure_count}"
        ),
    }
```

### Dataset Staleness Detection

```python
# src/monitoring/dataset_staleness.py
from scipy.stats import chi2_contingency
from collections import Counter

def check_dataset_staleness(
    dataset_cases: list,
    production_sample: list[dict],  # Recent production conversations
    significance_level: float = 0.05,
    sample_days: int = 14,
) -> dict:
    """
    Test whether the dataset's intent distribution still matches production.
    If not, the dataset is stale and needs refreshing.
    """
    dataset_counts = Counter(c.intent for c in dataset_cases)
    prod_counts = Counter(s["intent"] for s in production_sample)

    all_intents = sorted(set(list(dataset_counts.keys()) + list(prod_counts.keys())))
    dataset_vector = [dataset_counts.get(i, 0) for i in all_intents]
    prod_vector = [prod_counts.get(i, 0) for i in all_intents]

    chi2, p_value, dof, _ = chi2_contingency([dataset_vector, prod_vector])

    new_intents = [i for i in prod_counts if i not in dataset_counts]
    underrepresented = [
        i for i in all_intents
        if prod_counts.get(i, 0) / max(sum(prod_counts.values()), 1) > 0.05
        and dataset_counts.get(i, 0) < 3
    ]

    return {
        "is_stale": p_value < significance_level or len(new_intents) > 0,
        "p_value": round(p_value, 6),
        "new_production_intents": new_intents,
        "underrepresented_intents": underrepresented,
        "recommendation": (
            "Dataset refresh required: " + (
                f"New intents in production: {new_intents}." if new_intents
                else f"Intent distribution has significantly diverged (p={p_value:.4f})."
            )
        ) if p_value < significance_level or new_intents else "Dataset appears representative.",
    }
```

---

## Practical Workflows

### Drift Monitoring Dashboard Data Pipeline

```python
# scripts/daily_monitoring_job.py
"""
Daily cron job that feeds the monitoring dashboard with fresh quality metrics.
Run at: 06:00 UTC daily.
"""
import json
from datetime import datetime, timedelta
from pathlib import Path
from src.monitoring.scheduled_eval import run_scheduled_eval
from src.monitoring.psi import monitor_intent_distribution
from src.monitoring.feedback_signals import compute_feedback_metrics

def daily_monitoring_job():
    today = datetime.utcnow().strftime("%Y-%m-%d")

    # 1. Scheduled re-evaluation on golden dataset
    eval_results = run_scheduled_eval(
        dataset_path="data/golden/current/core.jsonl",
        model_version="gpt-4o-2024-11-20",  # Pinned version
        prompt_version="current",
        baseline_path="baselines/baseline_current.json",
    )

    # 2. Intent distribution PSI vs. golden dataset
    from src.data.golden_case import load_dataset
    from src.monitoring.production_logs import get_recent_conversations
    cases = load_dataset("data/golden/current/core.jsonl")
    prod_logs = get_recent_conversations(days=7)
    psi_result = monitor_intent_distribution(cases, prod_logs)

    # 3. User feedback metrics (from analytics store)
    from src.monitoring.feedback_signals import load_feedback_data
    feedback_df = load_feedback_data(days=7)
    feedback = compute_feedback_metrics(feedback_df)

    # 4. Aggregate and alert
    dashboard_entry = {
        "date": today,
        "quality_pass_rate": eval_results["current_pass_rate"],
        "quality_drift_detected": eval_results["drift_detected"],
        "intent_psi": psi_result["psi"],
        "dataset_alert": psi_result["alert"],
        "thumbs_down_rate": feedback.thumbs_down_rate,
        "escalation_rate": feedback.escalation_rate,
    }

    Path(f"reports/dashboard/{today}.json").write_text(json.dumps(dashboard_entry, indent=2))

    if eval_results["drift_detected"] or psi_result["alert"]:
        send_slack_alert(dashboard_entry)

    return dashboard_entry

def send_slack_alert(data: dict) -> None:
    """Post alert to Slack webhook. Implementation depends on your setup."""
    import os, requests
    webhook = os.environ.get("SLACK_WEBHOOK_URL")
    if not webhook:
        print("No Slack webhook configured. Printing alert:")
        print(json.dumps(data, indent=2))
        return
    requests.post(webhook, json={
        "text": f"AI Quality Drift Alert: pass_rate={data['quality_pass_rate']:.1%}, PSI={data['intent_psi']:.3f}"
    })
```

---

## Common Pitfalls

### Pitfall 1: Not Pinning the Model Version in Monitoring Runs
If you monitor with a floating model alias (e.g., `gpt-4o` without a date), a provider update changes both the system under test and the evaluator simultaneously, masking drift. Always pin model versions for monitoring.

### Pitfall 2: Treating a Single Bad Monitoring Run as Drift
One bad scheduled eval could be a fluke. Look for trends: two consecutive weeks of decline, not a single dip. Use statistical significance testing before triggering alerts.

### Pitfall 3: Not Refreshing the Dataset After Drift Is Detected
Detecting drift is only valuable if it leads to action. The standard remediation for intent distribution drift is dataset refresh — add new cases that cover the new production patterns. Define and document this process before you need it.

### Pitfall 4: Using Only Feedback Signals (Without Evaluation)
Thumbs-down rates and escalation rates are lagging indicators. A system can drift significantly before users express dissatisfaction. Always combine feedback signals with scheduled evaluation — feedback catches the user impact, evaluation catches the quality signal earlier.

---

## References

- Evidently AI documentation — https://docs.evidentlyai.com/
- whylogs documentation — https://whylogs.readthedocs.io/
- "Monitoring and Observability for ML" — https://madewithml.com/courses/mlops/monitoring/
- "Detecting Data Drift" — https://towardsdatascience.com/detecting-data-drift-using-machine-learning-production-systems-af09ea26a6b3
- Population Stability Index — https://mwburke.github.io/data%20science/2018/04/29/population-stability-index.html
