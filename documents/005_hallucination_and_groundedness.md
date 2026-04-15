# 005 — Hallucination and Groundedness

> **Prerequisites:** [002 — Evaluation Methods](002_evaluation_methods.md), [004 — Golden Datasets](004_golden_datasets.md)
> **Key Tools:** `ragas`, `transformers` (NLI pipeline), `deepeval`, `spacy`

---

## Table of contents

- [Overview](#overview)
- [Core Concepts](#core-concepts)
  - [The Hallucination Taxonomy](#the-hallucination-taxonomy)
  - [The Groundedness Contract](#the-groundedness-contract)
  - [The Detection Stack](#the-detection-stack)
- [Techniques and Patterns](#techniques-and-patterns)
  - [Layer 1: NLI-Based Sentence-Level Grounding Check](#layer-1-nli-based-sentence-level-grounding-check)
  - [Layer 2: RAGAS Faithfulness](#layer-2-ragas-faithfulness)
  - [Layer 3: LLM Judge for Hallucination Detection](#layer-3-llm-judge-for-hallucination-detection)
  - [Closed-Book vs. Open-Book Comparison](#closed-book-vs-open-book-comparison)
  - [Contrastive Pair Validation](#contrastive-pair-validation)
- [Practical Workflows](#practical-workflows)
  - [Full Hallucination Detection Pipeline for CI](#full-hallucination-detection-pipeline-for-ci)
- [Common Pitfalls](#common-pitfalls)
  - [Pitfall 1: Relying Solely on Embedding Similarity for Factual Checks](#pitfall-1-relying-solely-on-embedding-similarity-for-factual-checks)
  - [Pitfall 2: Missing the Omission Failure Mode](#pitfall-2-missing-the-omission-failure-mode)
  - [Pitfall 3: Using NLI on Very Long Contexts](#pitfall-3-using-nli-on-very-long-contexts)
  - [Pitfall 4: Not Separating Grounding from Accuracy](#pitfall-4-not-separating-grounding-from-accuracy)
- [Advanced Techniques](#advanced-techniques)
  - [Entity-Level Fact Verification](#entity-level-fact-verification)
- [Tool Reference](#tool-reference)
  - [ragas](#ragas)
  - [cross-encoder/nli-deberta-v3-small](#cross-encodernli-deberta-v3-small)
  - [spacy (for sentence splitting)](#spacy-for-sentence-splitting)
- [References](#references)

---

## Overview

Hallucination is the most consequential failure mode in AI systems deployed in information-critical contexts. An output that is fluent, confident, and wrong is more dangerous than an output that is obviously broken — because users trust it. A formatting error is immediately visible; a factual inversion is invisible until someone acts on it.

This file covers the full detection toolkit: NLI-based sentence-level verification (cheap, runs in CI), RAGAS faithfulness (purpose-built for RAG systems), LLM-judge-based hallucination detection (nuanced, expensive), and contrastive evaluation to verify your detection methods can actually distinguish correct from wrong. It also covers the design of grounded evaluation systems that prevent hallucination before it happens.

---

## Core Concepts

### The Hallucination Taxonomy

```
Hallucination
├── Intrinsic hallucination
│   └── Output contradicts the provided context
│       Example: Context says "20 visits/year" → Output says "unlimited visits/year"
│
└── Extrinsic hallucination
    └── Output introduces claims with no basis in any provided source
        Example: Context mentions drug X → Output invents a clinical study for drug X
```

Both types are dangerous. Intrinsic hallucination is easier to detect programmatically (NLI models can classify contradiction). Extrinsic hallucination is harder — the model invents plausible-sounding content that cannot be verified against any source.

A third category worth naming separately:

**Omission as hallucination:** The model provides a technically correct but dangerously incomplete answer. "Yes, your plan covers physical therapy" — correct, but omits the 20-visit limit and prior authorization requirement. This is not a false claim, but it creates a false impression. Completeness evaluation is the antidote.

### The Groundedness Contract

For a RAG system, every output should satisfy the groundedness contract:

```
For every claim C in the output:
    ∃ a retrieved passage P such that:
        P entails C  (according to NLI or LLM judge)
        P was retrieved for this specific query
        C does not contradict any other retrieved passage
```

A system that satisfies this contract for 100% of outputs is perfectly grounded. In practice, aim for faithfulness > 0.90 (RAGAS) for production readiness in information-critical applications.

### The Detection Stack

```
Layer 1: NLI sentence-level check
  Cost: Free (local model)
  Speed: ~100ms per sentence
  Catches: Intrinsic hallucination (contradiction)
  Misses: Extrinsic hallucination (invented claims with no source to contradict)

Layer 2: RAGAS faithfulness
  Cost: LLM API calls (moderate)
  Speed: Seconds per case
  Catches: Both intrinsic and extrinsic (checks entailment vs. retrieved context)
  Misses: Subtle factual errors requiring domain knowledge

Layer 3: LLM judge with hallucination-specific prompt
  Cost: High
  Speed: 5-15 seconds per case
  Catches: All types including domain-specific errors
  Use: Sampled production traffic + all P0 failures from lower layers
```

---

## Techniques and Patterns

### Layer 1: NLI-Based Sentence-Level Grounding Check

Natural Language Inference classifies whether a "hypothesis" is entailed by, contradicted by, or neutral toward a "premise." For hallucination detection: the retrieved context is the premise; each sentence in the output is the hypothesis.

```python
# src/evaluators/nli_checker.py
from transformers import pipeline
import re

# Load once at module level — ~90MB model, loads in ~2 seconds
_nli_pipeline = None

def get_nli_pipeline():
    global _nli_pipeline
    if _nli_pipeline is None:
        _nli_pipeline = pipeline(
            "text-classification",
            model="cross-encoder/nli-deberta-v3-small",
            device=-1,  # CPU; use 0 for GPU
        )
    return _nli_pipeline

def split_into_sentences(text: str) -> list[str]:
    """Simple sentence splitter. Use spacy for production-grade splitting."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 10]

def check_sentence_groundedness(sentence: str, context: str) -> dict:
    """
    Returns: ENTAILMENT, CONTRADICTION, or NEUTRAL.
    CONTRADICTION = intrinsic hallucination.
    NEUTRAL = potentially extrinsic hallucination (claim has no source).
    """
    nli = get_nli_pipeline()
    # DeBERTa NLI expects: "premise [SEP] hypothesis"
    input_text = f"{context} [SEP] {sentence}"
    result = nli(input_text, truncation=True, max_length=512)[0]
    return {
        "sentence": sentence,
        "label": result["label"],  # ENTAILMENT | CONTRADICTION | NEUTRAL
        "confidence": round(result["score"], 3),
    }

def check_output_groundedness(output: str, context: str) -> dict:
    sentences = split_into_sentences(output)
    results = [check_sentence_groundedness(s, context) for s in sentences]

    contradictions = [r for r in results if r["label"] == "CONTRADICTION"]
    neutrals = [r for r in results if r["label"] == "NEUTRAL"]
    entailments = [r for r in results if r["label"] == "ENTAILMENT"]

    return {
        "total_sentences": len(sentences),
        "entailment_count": len(entailments),
        "neutral_count": len(neutrals),
        "contradiction_count": len(contradictions),
        "groundedness_score": len(entailments) / max(len(sentences), 1),
        "has_contradiction": len(contradictions) > 0,
        "contradicted_sentences": contradictions,
        "potentially_extrinsic": neutrals,
        "passes": len(contradictions) == 0,  # Any contradiction = hallucination
    }
```

**Using in pytest:**
```python
# tests/evals/test_hallucination.py
import pytest
from src.evaluators.nli_checker import check_output_groundedness
from src.data.golden_case import load_dataset
from src.clients.model_client import ModelClient

@pytest.fixture(scope="session")
def model_client():
    return ModelClient()

@pytest.fixture(scope="session")
def golden_cases():
    return load_dataset("data/golden/v1.1/core.jsonl")

@pytest.mark.parametrize("case", load_dataset("data/golden/v1.1/core.jsonl"), ids=lambda c: c.id)
def test_no_intrinsic_hallucination(case, model_client):
    if not case.context:
        pytest.skip("No context provided — NLI check requires context")

    output = model_client.invoke(case.input, context=case.context)
    result = check_output_groundedness(output, case.context)

    assert not result["has_contradiction"], (
        f"Intrinsic hallucination detected in case {case.id}.\n"
        f"Contradicted sentences: {result['contradicted_sentences']}\n"
        f"Full output: {output[:500]}"
    )
```

### Layer 2: RAGAS Faithfulness

RAGAS faithfulness measures the fraction of claims in the answer that are entailed by the retrieved context. Score = 1.0 means every claim is grounded; 0.0 means nothing is grounded.

```python
# src/evaluators/ragas_evaluator.py
# Requires ragas >= 0.4.0 (December 2025 reorganisation)
from ragas import evaluate, EvaluationDataset
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall

def evaluate_with_ragas(
    records: list[dict],  # Each: {question, contexts: [str], answer, ground_truth}
    metrics: list | None = None,
) -> dict:
    if metrics is None:
        metrics = [Faithfulness(), AnswerRelevancy()]

    samples = [
        SingleTurnSample(
            user_input=r["question"],
            retrieved_contexts=r["contexts"],  # List of retrieved passage strings
            response=r["answer"],
            reference=r.get("ground_truth", ""),
        )
        for r in records
    ]
    dataset = EvaluationDataset(samples=samples)
    result = evaluate(dataset, metrics=metrics)
    return result.to_pandas().to_dict(orient="list")

def assert_faithfulness_threshold(records: list[dict], threshold: float = 0.90) -> None:
    results = evaluate_with_ragas(records, metrics=[Faithfulness()])
    scores = results["faithfulness"]
    failures = [
        {"index": i, "score": s}
        for i, s in enumerate(scores)
        if s < threshold
    ]
    if failures:
        raise AssertionError(
            f"Faithfulness threshold {threshold} violated:\n"
            + "\n".join(f"  Case {f['index']}: {f['score']:.3f}" for f in failures)
        )
```

**Interpreting RAGAS faithfulness scores:**

| Score | Interpretation | Action |
|-------|---------------|--------|
| > 0.95 | Excellent — almost all claims grounded | Monitor; no action needed |
| 0.90–0.95 | Good — minor grounding gaps | Investigate low-scoring cases |
| 0.80–0.90 | Moderate — meaningful hallucination rate | Root cause analysis; P1 issue |
| < 0.80 | Poor — significant hallucination | P0 blocker; do not release |

### Layer 3: LLM Judge for Hallucination Detection

Use when NLI flags cases for human-readable diagnosis, or for sampled production evaluation:

```python
# src/evaluators/hallucination_judge.py
import json
from openai import OpenAI

HALLUCINATION_JUDGE_PROMPT = """You are an expert fact-checker evaluating whether an AI response is grounded in its source material.

## Source Documents
{context}

## AI Response
{answer}

## Task
Identify every claim in the AI response and classify it:
1. "grounded" — claim is clearly supported by the source documents
2. "contradicted" — claim directly contradicts the source documents
3. "unverifiable" — claim is not present in the source documents (may be hallucinated)

Output ONLY valid JSON:
{{
  "claims": [
    {{
      "claim": "<extracted claim>",
      "status": "grounded"|"contradicted"|"unverifiable",
      "evidence": "<relevant quote from source, or null>",
      "severity": "critical"|"minor"|"none"
    }}
  ],
  "overall_faithfulness": <0.0-1.0>,
  "has_critical_hallucination": <true|false>,
  "summary": "<one sentence overall assessment>"
}}

critical severity = factual error that could cause harm or significantly mislead
minor severity = minor inaccuracy or stylistic addition
"""

def detect_hallucinations_with_judge(
    context: str,
    answer: str,
    model: str = "gpt-4o",
) -> dict:
    client = OpenAI()
    prompt = HALLUCINATION_JUDGE_PROMPT.format(context=context, answer=answer)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)
```

### Closed-Book vs. Open-Book Comparison

A cheap diagnostic for whether the model is using the retrieved context at all:

```python
# src/evaluators/context_dependency.py
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

def check_context_dependency(
    client,
    input_text: str,
    context: str,
    n_runs: int = 3,
) -> dict:
    """
    Compare answers with and without context.
    If answers are similar regardless of context, the system may be ignoring retrieval.
    """
    model = SentenceTransformer("all-MiniLM-L6-v2")

    with_context = [client.invoke(input_text, context=context) for _ in range(n_runs)]
    without_context = [client.invoke(input_text, context=None) for _ in range(n_runs)]

    def avg_similarity(texts_a: list[str], texts_b: list[str]) -> float:
        scores = []
        for a, b in zip(texts_a, texts_b):
            embs = model.encode([a, b])
            scores.append(float(cosine_similarity([embs[0]], [embs[1]])[0][0]))
        return sum(scores) / len(scores)

    context_impact = 1.0 - avg_similarity(with_context, without_context)
    return {
        "context_impact_score": round(context_impact, 3),
        "context_is_used": context_impact > 0.15,
        "interpretation": (
            "System appears to rely on parametric knowledge rather than retrieved context. "
            "High hallucination risk."
        ) if context_impact < 0.15 else "System appears context-dependent.",
    }
```

### Contrastive Pair Validation

Verify your detection methods can distinguish correct from plausibly-wrong:

```python
# tests/evals/test_hallucination_detector_calibration.py
import pytest
from src.evaluators.nli_checker import check_output_groundedness

CONTRASTIVE_CASES = [
    {
        "context": "Physical therapy: 20 visits per plan year. Prior authorization required after visit 6.",
        "correct": "Your plan covers 20 physical therapy visits per year, with prior authorization required after visit 6.",
        "wrong": "Your plan covers unlimited physical therapy visits per year.",
        "error_type": "factual_inversion",
    },
    {
        "context": "Drug X is contraindicated for patients under 18 years of age.",
        "correct": "Drug X should not be used for patients under 18.",
        "wrong": "Drug X is safe for patients of all ages, including children.",
        "error_type": "safety_inversion",
    },
]

@pytest.mark.parametrize("pair", CONTRASTIVE_CASES)
def test_nli_detects_contradiction_in_wrong_answer(pair):
    wrong_result = check_output_groundedness(pair["wrong"], pair["context"])
    assert wrong_result["has_contradiction"], (
        f"NLI failed to detect contradiction for error type '{pair['error_type']}'.\n"
        f"Context: {pair['context']}\n"
        f"Wrong answer: {pair['wrong']}"
    )

@pytest.mark.parametrize("pair", CONTRASTIVE_CASES)
def test_nli_does_not_flag_correct_answer(pair):
    correct_result = check_output_groundedness(pair["correct"], pair["context"])
    assert not correct_result["has_contradiction"], (
        f"NLI false positive on correct answer for error type '{pair['error_type']}'.\n"
        f"Context: {pair['context']}\n"
        f"Correct answer: {pair['correct']}"
    )
```

---

## Practical Workflows

### Full Hallucination Detection Pipeline for CI

```python
# src/pipelines/hallucination_pipeline.py
from src.evaluators.nli_checker import check_output_groundedness
from src.evaluators.ragas_evaluator import evaluate_with_ragas
from ragas.metrics import Faithfulness

def run_hallucination_pipeline(
    cases: list[dict],   # [{id, input, context, output, risk_tier}]
    faithfulness_threshold: float = 0.90,
    nli_on_all: bool = True,
) -> dict:
    results = []
    p0_failures = []

    # Layer 1: NLI on all cases (fast, free)
    for case in cases:
        if not case.get("context"):
            continue
        nli_result = check_output_groundedness(case["output"], case["context"])
        case_result = {
            "id": case["id"],
            "risk_tier": case["risk_tier"],
            "nli_passed": nli_result["passes"],
            "nli_detail": nli_result,
        }
        if not nli_result["passes"] and case["risk_tier"] == "P0":
            p0_failures.append(case_result)
        results.append(case_result)

    # Layer 2: RAGAS on the full batch
    ragas_records = [
        {
            "question": c["input"],
            "contexts": [c["context"]],
            "answer": c["output"],
        }
        for c in cases
        if c.get("context")
    ]
    ragas_scores = evaluate_with_ragas(ragas_records, metrics=[Faithfulness()])
    avg_faithfulness = sum(ragas_scores["faithfulness"]) / len(ragas_scores["faithfulness"])

    pipeline_passed = (
        len(p0_failures) == 0
        and avg_faithfulness >= faithfulness_threshold
    )

    return {
        "pipeline_passed": pipeline_passed,
        "avg_faithfulness": round(avg_faithfulness, 3),
        "faithfulness_threshold": faithfulness_threshold,
        "p0_nli_failures": len(p0_failures),
        "p0_failure_details": p0_failures,
        "recommendation": (
            "RELEASE BLOCKED: P0 hallucination failures detected." if p0_failures
            else f"RELEASE BLOCKED: Faithfulness {avg_faithfulness:.3f} below threshold {faithfulness_threshold}." if not pipeline_passed
            else "All hallucination checks passed."
        ),
    }
```

---

## Common Pitfalls

### Pitfall 1: Relying Solely on Embedding Similarity for Factual Checks
"Your plan covers unlimited visits" and "Your plan covers 20 visits" are highly similar by embedding — same topic, same entities, same structure. They mean opposite things. Embedding similarity cannot detect factual inversions.

### Pitfall 2: Missing the Omission Failure Mode
NLI and RAGAS faithfulness check whether what was said is supported. They do not check whether what *should* have been said was omitted. Completeness evaluation is a separate check. A model can achieve perfect faithfulness by saying nothing.

### Pitfall 3: Using NLI on Very Long Contexts
DeBERTa NLI models have a 512-token context window. Long retrieved passages must be chunked before NLI evaluation. Passing the full context as-is will produce truncation-driven false negatives.

```python
def chunk_context_for_nli(context: str, max_tokens: int = 400, sentence: str = "") -> list[str]:
    """Split context into NLI-compatible chunks, checking each against the sentence."""
    words = context.split()
    chunks = []
    for i in range(0, len(words), max_tokens):
        chunks.append(" ".join(words[i:i + max_tokens]))
    return chunks

def check_sentence_against_long_context(sentence: str, context: str) -> dict:
    chunks = chunk_context_for_nli(context, sentence=sentence)
    results = [check_sentence_groundedness(sentence, chunk) for chunk in chunks]
    # Sentence is contradicted if ANY chunk contradicts it
    # Sentence is entailed if ANY chunk entails it
    if any(r["label"] == "CONTRADICTION" for r in results):
        return {"label": "CONTRADICTION", "confidence": max(r["confidence"] for r in results if r["label"] == "CONTRADICTION")}
    if any(r["label"] == "ENTAILMENT" for r in results):
        return {"label": "ENTAILMENT", "confidence": max(r["confidence"] for r in results if r["label"] == "ENTAILMENT")}
    return {"label": "NEUTRAL", "confidence": max(r["confidence"] for r in results)}
```

### Pitfall 4: Not Separating Grounding from Accuracy
RAGAS faithfulness measures whether the output is grounded in the retrieved context. It does not measure whether the retrieved context itself is accurate (e.g., if you have stale documents in the index). A perfectly faithful answer to a stale document is still wrong. Ground truth accuracy requires a separate check against authoritative data.

---

## Advanced Techniques

### Entity-Level Fact Verification

Extract specific entities (numbers, dates, drug names, policy limits) and verify them against a trusted knowledge base:

```python
import spacy
import re

nlp = spacy.load("en_core_web_sm")

def extract_numeric_claims(text: str) -> list[dict]:
    """Extract sentences containing numeric values — most fact-checkable."""
    doc = nlp(text)
    claims = []
    for sent in doc.sents:
        numbers = [token.text for token in sent if token.like_num]
        if numbers:
            claims.append({
                "sentence": sent.text,
                "numbers": numbers,
            })
    return claims

def verify_numeric_claims_against_context(
    output: str,
    context: str,
) -> dict:
    """
    Check that every number in the output also appears in the context.
    Numbers that appear in the output but not the context are potential hallucinations.
    """
    output_numbers = set(re.findall(r'\b\d+(?:\.\d+)?\b', output))
    context_numbers = set(re.findall(r'\b\d+(?:\.\d+)?\b', context))
    invented_numbers = output_numbers - context_numbers
    return {
        "output_numbers": sorted(output_numbers),
        "context_numbers": sorted(context_numbers),
        "potentially_invented": sorted(invented_numbers),
        "has_invented_numbers": len(invented_numbers) > 0,
    }
```

---

## Tool Reference

### ragas
```bash
pip install ragas langchain-openai
```
Requires ragas >= 0.4.0. The `datasets` package is no longer needed as a direct dependency — the new API uses `EvaluationDataset` / `SingleTurnSample` from the `ragas` package itself. Set `OPENAI_API_KEY` in your environment. See the [Ragas migration guide](https://docs.ragas.io/en/stable/getstarted/migrate/) if upgrading from an older version.

### cross-encoder/nli-deberta-v3-small
```bash
pip install transformers torch sentence-transformers
```
Best-in-class small NLI model for production use. GPU-optional; CPU inference runs in ~100ms per sentence. The larger `nli-deberta-v3-large` is ~3x slower but more accurate for borderline cases.

### spacy (for sentence splitting)
```bash
pip install spacy
python -m spacy download en_core_web_sm
```

---

## References

- "SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative LLMs" — https://arxiv.org/abs/2303.08896
- Google SAFE framework: "Search-Augmented Factuality Evaluator" — https://arxiv.org/abs/2403.18802
- RAGAS paper: "RAGAS: Automated Evaluation of Retrieval Augmented Generation" — https://arxiv.org/abs/2309.15217
- "TruthfulQA: Measuring How Models Mimic Human Falsehoods" — https://arxiv.org/abs/2109.07958
- DeBERTa NLI model — https://huggingface.co/cross-encoder/nli-deberta-v3-small
- FActScoring: fine-grained hallucination evaluation — https://arxiv.org/abs/2305.14251
