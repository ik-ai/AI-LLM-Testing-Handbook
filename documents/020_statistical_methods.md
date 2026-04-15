# 020 — Statistical Methods for AI Testing

> **Prerequisites:** [002 — Evaluation Methods](002_evaluation_methods.md)
> **Key Tools:** `scipy`, `numpy`, `statsmodels`, `pandas`

---

## Table of contents

- [Overview](#overview)
- [Core Concepts](#core-concepts)
  - [Why Single-Run Point Estimates Are Insufficient](#why-single-run-point-estimates-are-insufficient)
  - [Sample Size and Statistical Power](#sample-size-and-statistical-power)
- [Techniques and Patterns](#techniques-and-patterns)
  - [Confidence Intervals on Pass Rate](#confidence-intervals-on-pass-rate)
  - [Repeated Sampling for Non-Deterministic Evaluation](#repeated-sampling-for-non-deterministic-evaluation)
  - [Comparing Two Model/Prompt Versions](#comparing-two-modelprompt-versions)
  - [Sample Size Determination](#sample-size-determination)
  - [Stratified Evaluation](#stratified-evaluation)
- [Practical Workflows](#practical-workflows)
  - [Complete Statistical Evaluation Report](#complete-statistical-evaluation-report)
- [Common Pitfalls](#common-pitfalls)
  - [Pitfall 1: Reporting Only the Point Estimate](#pitfall-1-reporting-only-the-point-estimate)
  - [Pitfall 2: Treating Numerical Difference as Statistical Significance](#pitfall-2-treating-numerical-difference-as-statistical-significance)
  - [Pitfall 3: Using the Wrong Test](#pitfall-3-using-the-wrong-test)
  - [Pitfall 4: Confusing Statistical with Practical Significance](#pitfall-4-confusing-statistical-with-practical-significance)
  - [Pitfall 5: Not Accounting for Multiple Comparisons](#pitfall-5-not-accounting-for-multiple-comparisons)
- [References](#references)

---

## Overview

Because AI outputs are non-deterministic, a single evaluation run is not sufficient evidence of quality. Running the same golden dataset once and reporting "87% pass rate" is a point estimate with unknown uncertainty. The true pass rate might be anywhere from 82% to 92% — and the difference matters when your release gate is set at 90%. This file covers the statistical rigor needed to make AI evaluation results defensible: repeated sampling, confidence intervals, effect size testing for model comparisons, sample size determination, and stratified evaluation to prevent aggregate metrics from hiding subgroup failures.

---

## Core Concepts

### Why Single-Run Point Estimates Are Insufficient

LLM evaluation is affected by two sources of variance:
1. **Model output variance**: Temperature > 0 produces different outputs for the same input
2. **Sampling variance**: Even at temperature=0, evaluating a sample of the golden dataset (not the full set) introduces uncertainty about the population quality

Both create uncertainty in your quality metrics. Reporting only a point estimate without an uncertainty range is like reporting a poll result without the margin of error — technically a number, but misleading.

**Minimum viable statistical rigor for AI testing:**
- Confidence intervals on aggregate metrics
- Repeated sampling for evaluation of non-deterministic outputs
- Statistical significance testing when comparing two model/prompt versions
- Stratified reporting (never only aggregate)

### Sample Size and Statistical Power

Before running an evaluation, estimate whether your dataset is large enough to detect the regression you care about:

```
You want to detect: pass rate drops from 92% to 89% (3% absolute)
With power: 0.80 (80% chance of detecting the drop if it exists)
At significance: 0.05

Required sample size: ~580 cases

Your golden dataset has 50 cases → your evaluation cannot reliably detect 3% regressions.
You need a larger dataset or must accept wider confidence intervals.
```

---

## Techniques and Patterns

### Confidence Intervals on Pass Rate

```python
# src/stats/confidence_intervals.py
import numpy as np
from scipy import stats

def proportion_confidence_interval(
    n_successes: int,
    n_total: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """
    Wilson confidence interval for a proportion.
    More accurate than normal approximation for small N or extreme proportions.
    """
    if n_total == 0:
        return 0.0, 0.0
    p = n_successes / n_total
    z = stats.norm.ppf((1 + confidence) / 2)
    n = n_total
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    margin = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)

def report_pass_rate_with_ci(results: list[bool], confidence: float = 0.95) -> dict:
    n = len(results)
    passes = sum(results)
    rate = passes / n
    lower, upper = proportion_confidence_interval(passes, n, confidence)
    return {
        "n": n,
        "pass_count": passes,
        "pass_rate": round(rate, 4),
        f"ci_{int(confidence*100)}_lower": round(lower, 4),
        f"ci_{int(confidence*100)}_upper": round(upper, 4),
        "margin_of_error": round((upper - lower) / 2, 4),
        "interpretation": (
            f"{rate:.1%} [{lower:.1%}, {upper:.1%}] at {confidence*100:.0f}% confidence. "
            f"True pass rate is unlikely outside this range."
        ),
    }

# Usage:
results = [True, False, True, True, True, False, True, True, True, True]
print(report_pass_rate_with_ci(results))
# → pass_rate: 0.8, ci_95_lower: 0.4918, ci_95_upper: 0.9429
# With only N=10, the interval is very wide — we cannot be confident the true rate is near 80%.
```

### Repeated Sampling for Non-Deterministic Evaluation

```python
# src/stats/repeated_sampling.py
import numpy as np
from scipy import stats

def evaluate_with_repeated_sampling(
    model_client,
    evaluator,
    cases: list[dict],
    n_runs: int = 5,
) -> dict:
    """
    Run each case N times and report score distributions.
    High variance on a case indicates an unstable prompt or edge case.
    """
    per_case_scores = {}

    for case in cases:
        run_scores = []
        for _ in range(n_runs):
            output = model_client.invoke(case["input"], context=case.get("context"))
            result = evaluator.evaluate(output, case)
            run_scores.append(result.score)
        per_case_scores[case["id"]] = run_scores

    # Case-level statistics
    case_stats = {}
    for case_id, scores in per_case_scores.items():
        case_stats[case_id] = {
            "mean": round(np.mean(scores), 4),
            "std": round(np.std(scores), 4),
            "min": round(min(scores), 4),
            "max": round(max(scores), 4),
            "is_unstable": np.std(scores) > 0.10,  # High variance = unstable
        }

    # Dataset-level statistics
    all_means = [s["mean"] for s in case_stats.values()]
    unstable_cases = [cid for cid, s in case_stats.items() if s["is_unstable"]]

    return {
        "n_cases": len(cases),
        "n_runs_per_case": n_runs,
        "dataset_mean_score": round(np.mean(all_means), 4),
        "dataset_score_std": round(np.std(all_means), 4),
        "unstable_cases": unstable_cases,
        "unstable_case_count": len(unstable_cases),
        "case_statistics": case_stats,
    }
```

### Comparing Two Model/Prompt Versions

```python
# src/stats/model_comparison.py
from scipy import stats
import numpy as np

def compare_model_versions(
    scores_a: list[float],  # Quality scores for version A (same cases as B)
    scores_b: list[float],  # Quality scores for version B
    case_ids: list[str],
    alpha: float = 0.05,
) -> dict:
    """
    Paired statistical test to determine if version B is significantly different from A.
    Uses Wilcoxon signed-rank test (non-parametric, appropriate for score distributions).
    """
    assert len(scores_a) == len(scores_b), "Score lists must be the same length (paired)"
    assert len(scores_a) >= 20, "Need at least 20 paired samples for reliable results"

    n = len(scores_a)
    deltas = [b - a for a, b in zip(scores_a, scores_b)]
    mean_delta = np.mean(deltas)

    # Wilcoxon signed-rank test
    statistic, p_value = stats.wilcoxon(scores_a, scores_b, alternative="two-sided")

    # Effect size: r = Z / sqrt(N)
    z_score = stats.norm.ppf(1 - p_value / 2)
    effect_size_r = abs(z_score) / np.sqrt(n)

    effect_magnitude = (
        "negligible" if effect_size_r < 0.10
        else "small" if effect_size_r < 0.30
        else "medium" if effect_size_r < 0.50
        else "large"
    )

    # Find biggest regressions (B much worse than A)
    regressions = sorted(
        [{"case_id": cid, "delta": round(b - a, 4)} for cid, a, b in zip(case_ids, scores_a, scores_b)
         if b - a < -0.10],
        key=lambda x: x["delta"]
    )

    return {
        "n_cases": n,
        "mean_score_a": round(np.mean(scores_a), 4),
        "mean_score_b": round(np.mean(scores_b), 4),
        "mean_delta": round(mean_delta, 4),
        "wilcoxon_statistic": round(statistic, 4),
        "p_value": round(p_value, 6),
        "statistically_significant": p_value < alpha,
        "effect_size_r": round(effect_size_r, 4),
        "effect_magnitude": effect_magnitude,
        "direction": "B is better" if mean_delta > 0 else "B is worse" if mean_delta < 0 else "No change",
        "largest_regressions": regressions[:5],
        "recommendation": (
            "Significant improvement" if p_value < alpha and mean_delta > 0
            else "Significant regression — investigate" if p_value < alpha and mean_delta < 0
            else "No statistically significant difference"
        ),
    }

def compare_pass_rates(
    n_pass_a: int, n_total_a: int,
    n_pass_b: int, n_total_b: int,
    alpha: float = 0.05,
) -> dict:
    """
    Chi-squared test for comparing pass/fail rates from two independent groups.
    Use when you have aggregate binary outcomes (not paired per-case results).
    For paired per-case comparisons, use McNemar's test instead.
    """
    rate_a = n_pass_a / n_total_a
    rate_b = n_pass_b / n_total_b

    # Chi-squared test for proportions
    from scipy.stats import chi2_contingency
    contingency = [
        [n_pass_a, n_total_a - n_pass_a],
        [n_pass_b, n_total_b - n_pass_b],
    ]
    chi2, p_value, dof, _ = chi2_contingency(contingency)

    return {
        "pass_rate_a": round(rate_a, 4),
        "pass_rate_b": round(rate_b, 4),
        "absolute_difference": round(rate_b - rate_a, 4),
        "chi2": round(chi2, 4),
        "p_value": round(p_value, 6),
        "statistically_significant": p_value < alpha,
        "recommendation": (
            "Statistically significant change in pass rate"
            if p_value < alpha else
            "No statistically significant change in pass rate"
        ),
    }
```

### Sample Size Determination

```python
# src/stats/sample_size.py
from scipy import stats
import math

def minimum_sample_size_for_proportion(
    baseline_rate: float,
    detectable_change: float,
    power: float = 0.80,
    alpha: float = 0.05,
    two_tailed: bool = True,
) -> int:
    """
    Calculate minimum N to detect a change in pass rate with given statistical power.

    Example: detect 3% drop from 92% (92% -> 89%) at 80% power:
    minimum_sample_size_for_proportion(0.92, -0.03)
    """
    p1 = baseline_rate
    p2 = baseline_rate + detectable_change
    q1, q2 = 1 - p1, 1 - p2

    if two_tailed:
        z_alpha = stats.norm.ppf(1 - alpha / 2)
    else:
        z_alpha = stats.norm.ppf(1 - alpha)
    z_beta = stats.norm.ppf(power)

    numerator = (z_alpha * math.sqrt(2 * (p1 + p2) / 2 * (1 - (p1 + p2) / 2)) +
                 z_beta * math.sqrt(p1 * q1 + p2 * q2)) ** 2
    denominator = (p2 - p1) ** 2

    return math.ceil(numerator / denominator)

def print_sample_size_table(baseline_rate: float = 0.90) -> None:
    """Print sample size requirements for different detectable changes."""
    print(f"Minimum sample sizes (baseline={baseline_rate:.0%}, 80% power, α=0.05)")
    print(f"{'Change':>10}  {'N Required':>12}  {'Interpretation':}")
    for delta in [-0.01, -0.02, -0.03, -0.05, -0.10]:
        n = minimum_sample_size_for_proportion(baseline_rate, delta)
        print(f"{delta:>+10.0%}  {n:>12,}  {'Current rate ' + f'{baseline_rate + delta:.0%}'}")
```

### Stratified Evaluation

```python
# src/stats/stratified_evaluation.py
from collections import defaultdict
import numpy as np
from src.stats.confidence_intervals import proportion_confidence_interval

def stratified_report(
    results: list[dict],  # Each: {case_id, pass, score, intent, risk_tier, ...}
    stratify_by: list[str],
    min_group_size: int = 5,
) -> dict:
    """
    Report quality metrics stratified by any dimension.
    Detects Simpson's Paradox: subgroups performing well or poorly
    that are invisible in the aggregate.
    """
    aggregate_pass_rate = sum(r["pass"] for r in results) / len(results)
    group_stats = {}

    for key in stratify_by:
        by_group = defaultdict(list)
        for r in results:
            group_val = r.get(key, "unknown")
            by_group[group_val].append(r)

        key_stats = {}
        for group, group_results in by_group.items():
            if len(group_results) < min_group_size:
                continue
            n = len(group_results)
            passes = sum(r["pass"] for r in group_results)
            pass_rate = passes / n
            lower, upper = proportion_confidence_interval(passes, n)
            scores = [r["score"] for r in group_results if r.get("score") is not None]
            key_stats[group] = {
                "n": n,
                "pass_rate": round(pass_rate, 4),
                "ci_95": (round(lower, 4), round(upper, 4)),
                "mean_score": round(np.mean(scores), 4) if scores else None,
            }

        # Find worst-performing group
        if key_stats:
            worst_group = min(key_stats, key=lambda g: key_stats[g]["pass_rate"])
            best_group = max(key_stats, key=lambda g: key_stats[g]["pass_rate"])
            disparity = key_stats[best_group]["pass_rate"] - key_stats[worst_group]["pass_rate"]

            group_stats[key] = {
                "groups": key_stats,
                "worst_group": worst_group,
                "best_group": best_group,
                "disparity": round(disparity, 4),
                "alert": disparity > 0.10,
            }

    # Simpson's Paradox check: a group can be worse than aggregate even when it looks fine
    simpsons_candidates = [
        key for key, stats in group_stats.items()
        if stats["alert"]
    ]

    return {
        "aggregate_pass_rate": round(aggregate_pass_rate, 4),
        "by_group": group_stats,
        "disparity_alerts": simpsons_candidates,
        "recommendation": (
            "Significant subgroup disparities detected: " + ", ".join(simpsons_candidates)
            if simpsons_candidates else "No significant subgroup disparities."
        ),
    }
```

---

## Practical Workflows

### Complete Statistical Evaluation Report

```python
# scripts/statistical_eval_report.py
"""
Generate a statistically rigorous evaluation report.
Run before every release decision.
"""
import json
from src.stats.confidence_intervals import report_pass_rate_with_ci
from src.stats.stratified_evaluation import stratified_report
from src.stats.model_comparison import compare_model_versions

def generate_statistical_report(
    current_results: list[dict],
    baseline_results: list[dict] | None = None,
) -> dict:
    passes = [r["pass"] for r in current_results]
    scores = [r["score"] for r in current_results if r.get("score")]

    report = {
        "overall": report_pass_rate_with_ci(passes),
        "stratified": stratified_report(current_results, ["intent", "risk_tier"]),
    }

    if baseline_results:
        # Must be paired (same case IDs in same order)
        base_by_id = {r["case_id"]: r for r in baseline_results}
        curr_by_id = {r["case_id"]: r for r in current_results}
        shared_ids = [cid for cid in curr_by_id if cid in base_by_id]

        if len(shared_ids) >= 20:
            scores_base = [base_by_id[cid]["score"] for cid in shared_ids]
            scores_curr = [curr_by_id[cid]["score"] for cid in shared_ids]
            report["comparison_vs_baseline"] = compare_model_versions(
                scores_base, scores_curr, shared_ids
            )

    return report

if __name__ == "__main__":
    import json
    from pathlib import Path
    # Load results and generate report
    results = json.loads(Path("reports/current_eval.json").read_text())
    report = generate_statistical_report(results["case_results"])
    Path("reports/statistical_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["overall"], indent=2))
```

---

## Common Pitfalls

### Pitfall 1: Reporting Only the Point Estimate
"87% accuracy" is not a quality claim — it is a sample estimate with unknown uncertainty. Add confidence intervals to every reported metric.

### Pitfall 2: Treating Numerical Difference as Statistical Significance
A pass rate drop from 92% to 90% on 50 cases is not statistically significant (the CI overlaps extensively). On 5,000 cases, the same drop is highly significant. Always test.

### Pitfall 3: Using the Wrong Test
Wilcoxon signed-rank: for continuous scores on paired (same-case) comparisons.
McNemar's: for binary pass/fail on **paired** comparisons (you have case-level outcomes for both versions — a 2×2 table of pass/pass, pass/fail, fail/pass, fail/fail).
Chi-squared (`chi2_contingency`): for binary outcomes on **unpaired** (independent) groups — you only have aggregate counts, not per-case pairs.
Kruskal-Wallis: for comparing more than 2 groups on continuous scores.
Using the wrong test produces wrong p-values.

### Pitfall 4: Confusing Statistical with Practical Significance
With N=10,000, a 0.1% pass rate difference will be statistically significant (p < 0.001) but practically irrelevant (the effect is invisible to users). Always report both p-value and effect size (Cohen's d for continuous, OR for binary).

### Pitfall 5: Not Accounting for Multiple Comparisons
If you test 20 quality dimensions at α=0.05, you expect to see 1 false positive by chance. Apply Bonferroni correction or FDR correction when testing multiple hypotheses simultaneously.

```python
from statsmodels.stats.multitest import multipletests

def apply_multiple_comparison_correction(
    p_values: list[float],
    method: str = "fdr_bh",  # Benjamini-Hochberg
    alpha: float = 0.05,
) -> list[bool]:
    """
    Returns list of booleans: True = reject null (significant after correction).
    """
    reject, corrected_p, _, _ = multipletests(p_values, alpha=alpha, method=method)
    return reject.tolist()
```

---

## References

- "Statistics for Machine Learning Engineers" — https://aman.ai/primers/ai/statistics/
- scipy.stats documentation — https://docs.scipy.org/doc/scipy/reference/stats.html
- "Think Stats" (free book) — Allen Downey — https://greenteapress.com/thinkstats/
- "An Introduction to Statistical Learning" — James, Witten, Hastie, Tibshirani
- statsmodels multiple comparison correction — https://www.statsmodels.org/stable/stats.html#multiple-tests-and-multiple-comparison-procedures
