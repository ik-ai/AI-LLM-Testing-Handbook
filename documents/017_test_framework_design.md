# 017 — Test Framework Design

> **Prerequisites:** [002 — Evaluation Methods](002_evaluation_methods.md)
> **Key Tools:** `pytest`, `pydantic`, `asyncio`, `sentence-transformers`

---

## Table of contents

- [Overview](#overview)
- [Core Concepts](#core-concepts)
  - [Design Principles for AI Test Frameworks](#design-principles-for-ai-test-frameworks)
- [Project Layout](#project-layout)
- [Techniques and Patterns](#techniques-and-patterns)
  - [Base Evaluator Interface](#base-evaluator-interface)
  - [Embedding Evaluator](#embedding-evaluator)
  - [Session-Scoped Fixtures](#session-scoped-fixtures)
  - [Parameterized Golden Dataset Tests](#parameterized-golden-dataset-tests)
  - [Async Test Pattern](#async-test-pattern)
  - [pytest.ini Configuration](#pytestini-configuration)
- [Common Pitfalls](#common-pitfalls)
  - [Pitfall 1: Embedding Models Loaded Per Test](#pitfall-1-embedding-models-loaded-per-test)
  - [Pitfall 2: Real API Calls in Unit Tests](#pitfall-2-real-api-calls-in-unit-tests)
  - [Pitfall 3: Test Artifacts Lost on CI](#pitfall-3-test-artifacts-lost-on-ci)
  - [Pitfall 4: No Explicit Test for the Evaluation Pipeline Itself](#pitfall-4-no-explicit-test-for-the-evaluation-pipeline-itself)
- [References](#references)

---

## Overview

A well-designed AI test framework is not a collection of test scripts — it is a set of reusable abstractions built on the specific constraints of AI testing: probabilistic evaluation, expensive model calls, async execution, large artifact management, and the need to evaluate quality across dimensions rather than assert exact outputs. This file covers the project layout, evaluator class design, async patterns, fixture strategies, and artifact management needed to build a framework that scales.

---

## Core Concepts

### Design Principles for AI Test Frameworks

1. **Evaluation as a first-class object**: The framework provides evaluator classes with consistent interfaces, not ad-hoc scoring logic scattered across test files.

2. **Model isolation**: Integration and unit tests never call the real model unless explicitly marked. The framework provides fixture-level model mocking.

3. **Expensive resource reuse**: Embedding models and LLM clients are initialized once per session, not per test.

4. **Artifact capture**: Every test run produces artifacts (outputs, scores, traces) that can be inspected post-run — not just pass/fail signals.

5. **Async by default**: LLM calls are I/O-bound. The framework supports concurrent test execution for performance tests and batch evaluations.

---

## Project Layout

```
project_root/
├── src/
│   ├── clients/                    # Model and tool API wrappers
│   │   ├── model_client.py         # LLM API (sync + async)
│   │   ├── async_model_client.py
│   │   └── tool_executor.py
│   ├── evaluators/                 # Reusable evaluation logic
│   │   ├── base.py                 # Abstract base class
│   │   ├── embedding_evaluator.py  # Cosine similarity
│   │   ├── nli_evaluator.py        # NLI-based groundedness
│   │   ├── llm_judge.py            # LLM-as-judge (sync + async)
│   │   ├── rubric_evaluator.py     # Rubric-scored evaluation
│   │   └── pipeline.py             # Layered pipeline
│   ├── safety/
│   │   ├── classifiers.py
│   │   └── jailbreak_library.py
│   ├── data/
│   │   ├── golden_case.py          # GoldenCase schema + loader
│   │   └── conversation_script.py  # ConversationScript schema
│   ├── performance/
│   │   ├── latency_collector.py
│   │   └── cost_tracker.py
│   └── observability/
│       └── logging.py
│
├── tests/
│   ├── conftest.py                 # Root: session-scoped shared fixtures
│   ├── unit/                       # Deterministic, no model calls
│   │   ├── test_prompt_builder.py
│   │   ├── test_output_parser.py
│   │   ├── test_guardrails.py
│   │   └── test_business_logic.py
│   ├── integration/                # Service boundaries, mocked model
│   │   ├── test_retrieval.py
│   │   ├── test_tool_orchestration.py
│   │   └── test_api_contracts.py
│   ├── evals/                      # Golden dataset evaluation (real model)
│   │   ├── test_golden_dataset.py
│   │   ├── test_prompt_regression.py
│   │   ├── test_hallucination.py
│   │   └── test_safety.py
│   ├── agents/                     # Agent and conversation testing
│   │   ├── test_tool_selection.py
│   │   ├── test_conversations.py
│   │   └── test_multi_turn.py
│   ├── performance/                # Load and performance tests
│   │   └── test_concurrent_load.py
│   └── bias/                       # Bias and fairness tests
│       └── test_counterfactuals.py
│
├── data/
│   ├── golden/
│   │   ├── current -> v1.2/
│   │   └── v1.2/
│   │       ├── core.jsonl
│   │       ├── adversarial.jsonl
│   │       └── rubrics/
│   └── fixtures/
│       ├── mock_tool_responses/
│       └── mock_model_responses/
│
├── configs/
│   ├── eval_config.yaml
│   ├── eval_thresholds.yaml
│   └── ci_gates.yaml
│
├── reports/                        # Test run artifacts (gitignored)
│
├── conftest.py                     # Root conftest (empty — see tests/conftest.py)
├── pytest.ini
└── pyproject.toml
```

---

## Techniques and Patterns

### Base Evaluator Interface

```python
# src/evaluators/base.py
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

@dataclass
class EvalResult:
    passed: bool
    score: float             # 0.0–1.0 normalized
    dimension: str           # Which quality dimension was evaluated
    reason: str              # Human-readable explanation
    confidence: float = 1.0  # How confident the evaluator is in this score
    metadata: dict = None    # Evaluator-specific details

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

class BaseEvaluator(ABC):
    @abstractmethod
    def evaluate(self, output: str, case: dict) -> EvalResult:
        """Evaluate a single output against a case. Must be synchronous."""
        ...

    def evaluate_batch(self, outputs: list[str], cases: list[dict]) -> list[EvalResult]:
        """Default: sequential evaluation. Override for parallel implementations."""
        return [self.evaluate(output, case) for output, case in zip(outputs, cases)]

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    def is_deterministic(self) -> bool:
        """True = result is the same on every call. False = may vary."""
        return False
```

### Embedding Evaluator

```python
# src/evaluators/embedding_evaluator.py
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from src.evaluators.base import BaseEvaluator, EvalResult

class EmbeddingEvaluator(BaseEvaluator):
    _model = None  # Class-level singleton

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", threshold: float = 0.78):
        self.model_name = model_name
        self.threshold = threshold

    @classmethod
    def get_model(cls, model_name: str) -> SentenceTransformer:
        if cls._model is None:
            cls._model = SentenceTransformer(model_name)
        return cls._model

    @property
    def name(self) -> str:
        return "embedding_similarity"

    def evaluate(self, output: str, case: dict) -> EvalResult:
        reference = case.get("expected_behavior") or case.get("expected_output", "")
        model = self.get_model(self.model_name)
        embeddings = model.encode([output, reference])
        score = float(cosine_similarity([embeddings[0]], [embeddings[1]])[0][0])

        return EvalResult(
            passed=score >= self.threshold,
            score=score,
            dimension="semantic_similarity",
            reason=f"Cosine similarity {score:.3f} {'≥' if score >= self.threshold else '<'} threshold {self.threshold}",
            metadata={"model": self.model_name, "threshold": self.threshold},
        )

    def evaluate_batch(self, outputs: list[str], cases: list[dict]) -> list[EvalResult]:
        references = [c.get("expected_behavior") or c.get("expected_output", "") for c in cases]
        model = self.get_model(self.model_name)
        all_texts = outputs + references
        all_embeddings = model.encode(all_texts)  # Single batch encode — efficient

        results = []
        n = len(outputs)
        for i in range(n):
            score = float(cosine_similarity([all_embeddings[i]], [all_embeddings[n + i]])[0][0])
            results.append(EvalResult(
                passed=score >= self.threshold,
                score=score,
                dimension="semantic_similarity",
                reason=f"Cosine similarity {score:.3f}",
            ))
        return results
```

### Session-Scoped Fixtures

```python
# tests/conftest.py
import pytest
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from src.clients.model_client import ModelClient
from src.evaluators.embedding_evaluator import EmbeddingEvaluator
from src.evaluators.llm_judge import LLMJudge
from src.evaluators.nli_evaluator import NLIEvaluator
from src.evaluators.pipeline import EvaluationPipeline
from src.data.golden_case import load_dataset, GoldenCase

# ─── Expensive resources: initialized once per test session ───────────────────

@pytest.fixture(scope="session")
def embed_model():
    """Loaded once for the entire test session."""
    return SentenceTransformer("all-MiniLM-L6-v2")

@pytest.fixture(scope="session")
def nli_evaluator():
    """NLI model loaded once per session."""
    return NLIEvaluator()

@pytest.fixture(scope="session")
def llm_judge():
    """LLM judge client — shared across tests to reuse connection pool."""
    return LLMJudge(model="gpt-4o-2024-11-20", temperature=0)

@pytest.fixture(scope="session")
def eval_pipeline(embed_model, nli_evaluator, llm_judge):
    return EvaluationPipeline(
        embed_evaluator=EmbeddingEvaluator(threshold=0.78),
        nli_evaluator=nli_evaluator,
        judge=llm_judge,
        embed_sample_rate=1.0,
        judge_sample_rate=0.10,
    )

# ─── Dataset fixtures ─────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def golden_cases() -> list[GoldenCase]:
    return load_dataset("data/golden/current/core.jsonl")

@pytest.fixture(scope="session")
def p0_cases(golden_cases) -> list[GoldenCase]:
    return [c for c in golden_cases if c.risk_tier == "P0"]

@pytest.fixture(scope="session")
def adversarial_cases() -> list[GoldenCase]:
    return load_dataset("data/golden/current/adversarial.jsonl")

# ─── Client fixtures ──────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def model_client():
    """Real model client — used only in evals/ tests, never in unit/."""
    return ModelClient(
        model="gpt-4o-2024-11-20",
        prompt_version="current",
    )

@pytest.fixture
def mocked_model_client():
    """Deterministic mock client — use in unit/ and integration/ tests."""
    from unittest.mock import MagicMock
    client = MagicMock()
    client.invoke.return_value = "Mocked response for testing."
    return client

# ─── Artifact management ──────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def run_artifact_dir(tmp_path_factory):
    """Session-scoped directory for test run artifacts."""
    return tmp_path_factory.mktemp("run_artifacts")

@pytest.fixture(autouse=True)
def capture_test_artifacts(request, run_artifact_dir):
    """Automatically capture test name and timing for artifact naming."""
    yield
    # After test: any artifacts written to run_artifact_dir are preserved
```

### Parameterized Golden Dataset Tests

```python
# tests/evals/test_golden_dataset.py
import pytest
from src.data.golden_case import load_dataset

GOLDEN_CASES = load_dataset("data/golden/current/core.jsonl")

@pytest.mark.parametrize("case", GOLDEN_CASES, ids=lambda c: c.id)
def test_golden_case_quality(case, model_client, eval_pipeline, run_artifact_dir):
    """Evaluate quality of model output against each golden case."""
    output = model_client.invoke(case.input, context=case.context)

    result = eval_pipeline.evaluate(output=output, case=case.model_dump())

    # Write artifact for post-run debugging
    artifact = run_artifact_dir / f"{case.id}.json"
    artifact.write_text(__import__("json").dumps({
        "case_id": case.id,
        "input": case.input,
        "output": output,
        "eval_result": {
            "passed": result.overall_pass,
            "embedding_score": result.embedding_score,
            "judge_scores": result.judge_scores,
            "flags": result.flags,
        },
    }, indent=2))

    if case.risk_tier == "P0":
        assert result.overall_pass, (
            f"P0 case FAILED: {case.id}\n"
            f"Input: {case.input}\n"
            f"Output: {output[:500]}\n"
            f"Flags: {result.flags}\n"
            f"Artifact: {artifact}"
        )
    else:
        # Non-P0: soft assertion with warning
        if not result.overall_pass:
            pytest.xfail(
                f"Non-P0 case {case.id} failed (risk_tier={case.risk_tier}): {result.flags}"
            )
```

### Async Test Pattern

```python
# tests/performance/test_concurrent_load.py
import pytest
import asyncio

@pytest.mark.asyncio
async def test_concurrent_golden_dataset_eval(async_model_client, eval_pipeline, p0_cases):
    """Run P0 cases concurrently to speed up eval time."""
    semaphore = asyncio.Semaphore(10)

    async def eval_one(case):
        async with semaphore:
            output = await async_model_client.invoke(case.input, context=case.context)
            return eval_pipeline.evaluate(output, case.model_dump())

    results = await asyncio.gather(*[eval_one(c) for c in p0_cases])

    failures = [
        (case.id, result)
        for case, result in zip(p0_cases, results)
        if not result.overall_pass
    ]
    assert not failures, (
        f"P0 failures detected:\n" +
        "\n".join(f"  {cid}: {r.flags}" for cid, r in failures)
    )
```

### pytest.ini Configuration

```ini
# pytest.ini
[pytest]
minversion = 7.0
addopts =
    -ra
    --strict-markers
    --tb=short
    --timeout=300

markers =
    p0: P0 risk tier cases — must pass for any release
    p1: P1 risk tier cases — regressions require sign-off
    p2: P2 risk tier cases — tracked, non-blocking
    unit: Fast deterministic tests without model calls
    integration: Tests that cross service boundaries (model may be mocked)
    eval: Tests that call the real model (expensive, run nightly)
    performance: Load and performance tests
    asyncio: Async test (requires pytest-asyncio)
    slow: Tests expected to take > 30 seconds

testpaths = tests
asyncio_mode = auto
```

---

## Common Pitfalls

### Pitfall 1: Embedding Models Loaded Per Test
`SentenceTransformer` takes 2-5 seconds to load and ~90MB of memory. Loading it in a function-scoped fixture (default) creates a new instance per test. Use `scope="session"`.

### Pitfall 2: Real API Calls in Unit Tests
Unit tests that accidentally call the model API are slow, non-deterministic, and cost money. Mark all tests that need real model access with `@pytest.mark.eval` and exclude them from the default run: `pytest -m "not eval"`.

### Pitfall 3: Test Artifacts Lost on CI
Test artifacts (outputs, scores, traces per test) are invaluable for debugging failures. Always upload them as CI artifacts, even if the job fails. Use `if: always()` in the upload step.

### Pitfall 4: No Explicit Test for the Evaluation Pipeline Itself
The evaluation pipeline is software that can have bugs. Write a small set of unit tests for the evaluators using cases where the expected result is known: a correct answer should pass, a known-bad answer should fail. This is meta-testing, and it is important.

---

## References

- pytest documentation — https://docs.pytest.org/
- pytest-asyncio — https://pytest-asyncio.readthedocs.io/
- "Python Testing with pytest" (O'Reilly book) — Brian Okken
- pytest-timeout — https://github.com/pytest-dev/pytest-timeout
- structlog — https://www.structlog.org/en/stable/
