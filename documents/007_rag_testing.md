# 007 — RAG System Testing

> **Prerequisites:** [005 — Hallucination and Groundedness](005_hallucination_and_groundedness.md)
> **Key Tools:** `ragas`, `langchain`, `sentence-transformers`, vector store client libraries

---

## Table of contents

- [Overview](#overview)
- [Core Concepts](#core-concepts)
  - [The RAG Quality Framework](#the-rag-quality-framework)
  - [Retrieval Quality Metrics](#retrieval-quality-metrics)
  - [The Ragas Metric Taxonomy](#the-ragas-metric-taxonomy)
- [Techniques and Patterns](#techniques-and-patterns)
  - [Retrieval Evaluation](#retrieval-evaluation)
  - [Building a Retrieval Evaluation Set](#building-a-retrieval-evaluation-set)
  - [End-to-End RAGAS Evaluation](#end-to-end-ragas-evaluation)
  - [Chunking Strategy Evaluation](#chunking-strategy-evaluation)
  - [Index Freshness Testing](#index-freshness-testing)
- [Practical Workflows](#practical-workflows)
  - [Full RAG Test Suite Structure](#full-rag-test-suite-structure)
- [Common Pitfalls](#common-pitfalls)
  - [Pitfall 1: Evaluating Only the Final Answer](#pitfall-1-evaluating-only-the-final-answer)
  - [Pitfall 2: Fixed Retrieval Evaluation Set Not Updated After Index Changes](#pitfall-2-fixed-retrieval-evaluation-set-not-updated-after-index-changes)
  - [Pitfall 3: Ignoring Context Length Impact](#pitfall-3-ignoring-context-length-impact)
  - [Pitfall 4: Not Testing Retrieval Under Adversarial Queries](#pitfall-4-not-testing-retrieval-under-adversarial-queries)
- [Advanced Techniques](#advanced-techniques)
  - [Reranker Evaluation](#reranker-evaluation)
- [Tool Reference](#tool-reference)
  - [ragas](#ragas)
  - [sentence-transformers for retrieval evaluation](#sentence-transformers-for-retrieval-evaluation)
  - [langchain for retriever abstraction](#langchain-for-retriever-abstraction)
- [References](#references)

---

## Overview

Retrieval-Augmented Generation (RAG) introduces a two-stage quality problem: retrieval quality and generation quality, each with distinct failure modes. A perfect retriever feeding a poor generator still produces hallucinations. A perfect generator given bad retrieval produces confidently-wrong answers grounded in irrelevant content. You must test both stages independently and together.

This file covers retrieval evaluation metrics (precision@k, recall@k, MRR, NDCG, context relevance), generation evaluation given retrieved context (RAGAS faithfulness, answer relevance, context utilization), end-to-end pipeline testing, chunking strategy impact, and index freshness monitoring.

---

## Core Concepts

### The RAG Quality Framework

```
RAG Pipeline
     │
     ├── Stage 1: Retrieval
     │       ├── Query understanding
     │       ├── Document retrieval (vector search / hybrid)
     │       └── Context selection / re-ranking
     │
     └── Stage 2: Generation
             ├── Context utilization (does the model use what was retrieved?)
             ├── Faithfulness (does the output stay grounded in context?)
             └── Answer relevance (does the output answer the question?)

Each stage has independent failure modes:
┌─────────────────────────────────────────────────────────┐
│ Retrieval failures                                      │
│   Wrong documents retrieved (low precision)             │
│   Relevant documents missed (low recall)                │
│   Documents retrieved but ranked poorly (low MRR/NDCG) │
│   Documents are stale / outdated                        │
│   Query-document semantic mismatch                      │
├─────────────────────────────────────────────────────────┤
│ Generation failures given retrieved context             │
│   Model ignores retrieved context (uses parametric know.)│
│   Model contradicts retrieved context (hallucination)   │
│   Model cherry-picks from context (low completeness)    │
│   Model includes irrelevant context (low precision use) │
└─────────────────────────────────────────────────────────┘
```

### Retrieval Quality Metrics

**Precision@k:** Of the top-k retrieved documents, what fraction are relevant?
```
Precision@3 = (# relevant docs in top 3) / 3
```
Best when you care about quality of results at a fixed cutoff (e.g., you always use top-3).

**Recall@k:** Of all relevant documents that exist, what fraction appear in the top-k?
```
Recall@10 = (# relevant docs in top 10) / (total relevant docs)
```
Best when missing a relevant document causes a downstream failure.

**Mean Reciprocal Rank (MRR):** Average of 1/rank_of_first_relevant_doc across queries.
```
MRR = mean(1 / rank_of_first_relevant_document)
MRR=1.0 → relevant doc always at rank 1
MRR=0.5 → relevant doc on average at rank 2
```
Best for single-answer queries where you care about the first hit.

**NDCG@k (Normalized Discounted Cumulative Gain):** Measures ranking quality with diminishing credit for lower-ranked results. Accounts for multiple relevance levels (highly relevant vs. partially relevant).

For most RAG QA systems: track Precision@3, Recall@10, and MRR. NDCG adds value when you have graded relevance judgments.

### The Ragas Metric Taxonomy

Ragas has grown well beyond the original four metrics. Understanding the full taxonomy prevents misuse — applying a metric to a context it was not designed for, or selecting a metric type that cannot be compared across runs.

**Metric types:**

| Type | What it produces | When to use it |
|------|-----------------|----------------|
| **Discrete** | A category label (e.g. `entailed` / `contradicted` / `neutral`) | Pass/fail gates; cases where a score would be misleading |
| **Numeric** | A continuous score in [0, 1] | Threshold-based gates; trend monitoring; aggregation |
| **Ranking** | An ordered preference between two or more candidates | Pairwise version comparison; re-ranker evaluation |

Do not mix metric types in a single aggregate score — a discrete faithfulness label and a numeric context precision score cannot be meaningfully combined.

**Core single-turn metrics (current Ragas):**

| Metric | Type | Measures | Requires |
|--------|------|----------|---------|
| **Faithfulness** | Discrete/Numeric | Are all output claims entailed by the retrieved context? | question, contexts, answer |
| **Answer Relevance** | Numeric | Does the answer address the question asked? | question, answer |
| **Context Precision** | Numeric | Are retrieved docs ranked with relevant ones first? | question, contexts, ground_truth |
| **Context Recall** | Numeric | Does retrieved context cover everything needed to answer? | question, contexts, ground_truth |
| **FactualCorrectness** | Numeric | Do factual claims in the answer match the ground truth? (distinct from faithfulness — measures correctness, not just grounding) | answer, ground_truth |
| **MultiModalFaithfulness** | Discrete/Numeric | Are claims in a multimodal answer (with images) grounded in the retrieved visual+text context? | question, contexts (images+text), answer |
| **MultiModalRelevance** | Numeric | Does a multimodal answer address the question, considering both text and image content? | question, answer (multimodal) |

**FactualCorrectness vs Faithfulness:** Faithfulness checks whether the answer is *grounded in the retrieved context* — it can be high even when the context is wrong. FactualCorrectness checks whether the answer is *factually accurate relative to a known ground truth*. Use both together: faithfulness catches hallucination relative to context; FactualCorrectness catches retrieval failures that caused the context to be wrong in the first place.

**Ragas v0.4.x migration note (December 2025):** Ragas v0.4.0 reorganized the package structure and moved to the `vibrantlabsai` organization on PyPI and GitHub. The top-level API (e.g. `from ragas.metrics import Faithfulness`) still works, but if you pin to `explodinggradients/ragas` via git URL you should update to `vibrantlabsai/ragas`. The dataset API also changed: `EvaluationDataset` and `SingleTurnSample` replace the old dictionary-based `Dataset` format. See the [Ragas migration guide](https://docs.ragas.io/en/stable/getstarted/migrate/) for a complete diff.

**Multi-turn metrics:**

For conversational RAG systems, standard single-turn metrics undercount quality problems — a model can be faithful on each individual turn while failing to maintain consistency across turns or correctly incorporating user corrections. Ragas provides multi-turn versions of core metrics that evaluate the full conversation trajectory:

```python
from ragas.metrics import MultiTurnFaithfulness, MultiTurnAnswerRelevance

# Multi-turn evaluation requires a list of message turns, not a single QA pair
multi_turn_dataset = [
    {
        "user_input": conversation_history,  # list of {role, content} dicts
        "response": final_agent_response,
        "retrieved_contexts": contexts_per_turn,
    }
    for conversation_history, final_agent_response, contexts_per_turn in eval_cases
]
```

**AgentGoalAccuracy (agentic RAG):**

When the RAG system drives or assists an agent — retrieving policy documents to inform tool calls or populate multi-step workflows — standard retrieval metrics do not capture whether the *agent* achieved the user's goal. `AgentGoalAccuracy` evaluates the end-to-end outcome: did the agent complete the task the user intended, given the information retrieved?

```python
from ragas.metrics import AgentGoalAccuracy

# Requires: user_goal, agent_response, and optionally a reference_action_sequence
goal_accuracy_metric = AgentGoalAccuracy()
```

Use `AgentGoalAccuracy` as an E2E signal alongside component metrics. A high context-recall score with a low goal-accuracy score means the retriever is finding the right documents but the agent is failing to act on them correctly.

> **Reference:** Ragas metrics overview — [docs.ragas.io/en/stable/concepts/metrics/overview/](https://docs.ragas.io/en/stable/concepts/metrics/overview/)

---

## Techniques and Patterns

### Retrieval Evaluation

Build a retrieval evaluation set: queries paired with relevance-labeled documents.

```python
# src/evaluators/retrieval_evaluator.py
import numpy as np
from dataclasses import dataclass
from typing import Optional

@dataclass
class RetrievalCase:
    query: str
    relevant_doc_ids: list[str]         # Ground truth: which docs are relevant
    retrieved_doc_ids: list[str]         # What your system actually returned
    relevance_scores: Optional[list[float]] = None  # Similarity scores (if available)

def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    top_k = retrieved[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / k

def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0  # No relevant docs = trivially recalled
    top_k = set(retrieved[:k])
    hits = len(top_k & relevant)
    return hits / len(relevant)

def mean_reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, doc_id in enumerate(retrieved, 1):
        if doc_id in relevant:
            return 1.0 / i
    return 0.0

def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Binary relevance version of NDCG."""
    dcg = sum(
        (1 if doc_id in relevant else 0) / np.log2(rank + 1)
        for rank, doc_id in enumerate(retrieved[:k], 1)
    )
    # Ideal DCG: all relevant docs at top positions
    ideal_hits = min(len(relevant), k)
    idcg = sum(1 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0

def evaluate_retrieval(cases: list[RetrievalCase], k: int = 5) -> dict:
    precisions, recalls, mrrs, ndcgs = [], [], [], []
    failures = []

    for case in cases:
        relevant = set(case.relevant_doc_ids)
        p_k = precision_at_k(case.retrieved_doc_ids, relevant, k)
        r_k = recall_at_k(case.retrieved_doc_ids, relevant, k)
        mrr = mean_reciprocal_rank(case.retrieved_doc_ids, relevant)
        ndcg = ndcg_at_k(case.retrieved_doc_ids, relevant, k)

        precisions.append(p_k)
        recalls.append(r_k)
        mrrs.append(mrr)
        ndcgs.append(ndcg)

        if p_k < 0.5 or recall_at_k(case.retrieved_doc_ids, relevant, k=10) < 0.7:
            failures.append({
                "query": case.query,
                "precision@k": round(p_k, 3),
                "recall@k": round(r_k, 3),
            })

    return {
        f"mean_precision@{k}": round(np.mean(precisions), 3),
        f"mean_recall@{k}": round(np.mean(recalls), 3),
        "mean_mrr": round(np.mean(mrrs), 3),
        f"mean_ndcg@{k}": round(np.mean(ndcgs), 3),
        "low_quality_retrievals": failures,
    }
```

### Building a Retrieval Evaluation Set

```python
# src/data/retrieval_eval_set.py
from dataclasses import dataclass
import json

@dataclass
class RetrievalLabel:
    query: str
    relevant_doc_ids: list[str]
    relevance_grades: dict[str, int]  # doc_id -> 0(irrelevant), 1(partial), 2(highly relevant)
    notes: str = ""

def label_retrieval_results(
    retriever,
    queries: list[str],
    k: int = 10,
) -> list[dict]:
    """
    Retrieve top-k docs for each query and structure for human labeling.
    Humans annotate relevance; results feed back into RetrievalLabel.
    """
    labeling_tasks = []
    for query in queries:
        retrieved = retriever.retrieve(query, k=k)
        labeling_tasks.append({
            "query": query,
            "retrieved_docs": [
                {"id": doc.id, "content": doc.content[:500], "score": doc.score}
                for doc in retrieved
            ],
            "instructions": "For each document, mark relevance: 0=irrelevant, 1=partially relevant, 2=highly relevant",
        })
    return labeling_tasks
```

Relevance labeling can also be automated using an LLM judge for scale:

```python
import json
from openai import OpenAI

RELEVANCE_JUDGE_PROMPT = """Given a user query and a document, rate the document's relevance.

Query: {query}

Document:
{document}

Rate relevance:
- 2: Document directly answers or strongly supports the query
- 1: Document is related but only partially useful
- 0: Document is irrelevant to the query

Output ONLY valid JSON: {{"relevance": 0|1|2, "reason": "<one sentence>"}}
"""

def auto_label_relevance(query: str, doc_content: str, model: str = "gpt-4o-mini") -> int:
    client = OpenAI()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": RELEVANCE_JUDGE_PROMPT.format(
            query=query, document=doc_content[:1000]
        )}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)["relevance"]
```

### End-to-End RAGAS Evaluation

```python
# src/evaluators/rag_evaluator.py
# Requires ragas >= 0.4.0 (December 2025 reorganisation)
from ragas import evaluate, EvaluationDataset
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
)
import json

def build_ragas_dataset(
    cases: list[dict],  # Each: {question, contexts: [str], answer, ground_truth}
) -> EvaluationDataset:
    samples = [
        SingleTurnSample(
            user_input=c["question"],
            retrieved_contexts=c["contexts"],  # List of retrieved passage strings
            response=c["answer"],
            reference=c.get("ground_truth", ""),
        )
        for c in cases
    ]
    return EvaluationDataset(samples=samples)

def evaluate_rag_pipeline(cases: list[dict]) -> dict:
    dataset = build_ragas_dataset(cases)
    results = evaluate(
        dataset,
        metrics=[Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()],
    )
    df = results.to_pandas()

    # Per-case failures
    faithfulness_failures = df[df["faithfulness"] < 0.85][["question", "faithfulness"]].to_dict("records")
    context_precision_failures = df[df["context_precision"] < 0.70][["question", "context_precision"]].to_dict("records")

    return {
        "faithfulness": round(df["faithfulness"].mean(), 3),
        "answer_relevancy": round(df["answer_relevancy"].mean(), 3),
        "context_precision": round(df["context_precision"].mean(), 3),
        "context_recall": round(df["context_recall"].mean(), 3),
        "faithfulness_failures": faithfulness_failures,
        "context_precision_failures": context_precision_failures,
        "release_blocked": df["faithfulness"].mean() < 0.90,
    }
```

### Chunking Strategy Evaluation

Chunking strategy (chunk size, overlap, splitting method) directly impacts retrieval quality. A chunk too small loses context; too large dilutes relevance.

```python
# src/evaluators/chunking_evaluator.py
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

def evaluate_chunking_strategy(
    queries: list[str],
    documents: list[str],
    chunk_sizes: list[int] = [256, 512, 1024],
    overlap_ratios: list[float] = [0.0, 0.1, 0.25],
) -> dict:
    """
    Compare retrieval quality across different chunking configurations.
    Returns the configuration with best mean retrieval similarity.
    """
    model = SentenceTransformer("all-MiniLM-L6-v2")
    query_embeddings = model.encode(queries)

    results = []
    for chunk_size in chunk_sizes:
        for overlap_ratio in overlap_ratios:
            overlap = int(chunk_size * overlap_ratio)
            chunks = chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)
            chunk_embeddings = model.encode([c["text"] for c in chunks])

            # For each query, find max similarity to any chunk
            query_scores = []
            for q_emb in query_embeddings:
                sims = cosine_similarity([q_emb], chunk_embeddings)[0]
                query_scores.append(float(sims.max()))

            results.append({
                "chunk_size": chunk_size,
                "overlap": overlap,
                "n_chunks": len(chunks),
                "mean_top_similarity": round(sum(query_scores) / len(query_scores), 3),
                "min_top_similarity": round(min(query_scores), 3),
            })

    results.sort(key=lambda r: r["mean_top_similarity"], reverse=True)
    return {
        "configurations_tested": len(results),
        "best_configuration": results[0],
        "all_results": results,
    }

def chunk_documents(documents: list[str], chunk_size: int, overlap: int) -> list[dict]:
    """Simple word-based chunking with overlap."""
    chunks = []
    for doc_idx, doc in enumerate(documents):
        words = doc.split()
        step = chunk_size - overlap
        for i in range(0, len(words), step):
            chunk_words = words[i:i + chunk_size]
            if len(chunk_words) < chunk_size // 4:
                break  # Skip tiny trailing chunks
            chunks.append({
                "doc_idx": doc_idx,
                "chunk_idx": i // step,
                "text": " ".join(chunk_words),
            })
    return chunks
```

### Index Freshness Testing

Stale documents in the retrieval index cause the model to answer from outdated information. Test index freshness as part of the pipeline:

```python
# src/evaluators/index_freshness.py
from datetime import datetime, timedelta

def check_index_freshness(
    index_client,
    expected_doc_ids: list[str],
    max_age_days: int = 30,
) -> dict:
    """
    Verify that expected documents exist in the index and are recent.
    expected_doc_ids: canonical IDs of documents that must be in the index.
    """
    missing_docs = []
    stale_docs = []
    cutoff = datetime.utcnow() - timedelta(days=max_age_days)

    for doc_id in expected_doc_ids:
        doc = index_client.get_document(doc_id)
        if doc is None:
            missing_docs.append(doc_id)
            continue
        if doc.last_updated < cutoff:
            stale_docs.append({
                "doc_id": doc_id,
                "last_updated": doc.last_updated.isoformat(),
                "days_stale": (datetime.utcnow() - doc.last_updated).days,
            })

    return {
        "total_checked": len(expected_doc_ids),
        "missing": missing_docs,
        "stale": stale_docs,
        "index_is_fresh": len(missing_docs) == 0 and len(stale_docs) == 0,
    }

def detect_retrieval_quality_degradation(
    retriever,
    sentinel_queries: list[dict],  # [{query, expected_top_doc_id}]
) -> dict:
    """
    Run sentinel queries that should always retrieve a specific document.
    Failure means the index has drifted or the embedding space has changed.
    """
    failures = []
    for sentinel in sentinel_queries:
        results = retriever.retrieve(sentinel["query"], k=5)
        retrieved_ids = [r.id for r in results]
        if sentinel["expected_top_doc_id"] not in retrieved_ids:
            failures.append({
                "query": sentinel["query"],
                "expected": sentinel["expected_top_doc_id"],
                "got": retrieved_ids[:3],
            })
    return {
        "sentinel_queries": len(sentinel_queries),
        "failures": failures,
        "retrieval_healthy": len(failures) == 0,
    }
```

---

## Practical Workflows

### Full RAG Test Suite Structure

```
tests/rag/
├── test_retrieval_quality.py     # Retrieval metrics on labeled dataset
├── test_generation_grounding.py  # RAGAS faithfulness on full pipeline
├── test_index_freshness.py       # Document freshness + sentinel queries
├── test_chunking_regression.py   # Chunking config change detection
└── test_end_to_end_rag.py        # Full pipeline against golden dataset
```

```python
# tests/rag/test_retrieval_quality.py
import pytest
import json
from src.evaluators.retrieval_evaluator import evaluate_retrieval, RetrievalCase

@pytest.fixture(scope="session")
def retrieval_eval_set():
    with open("data/retrieval_eval/labeled_v1.jsonl") as f:
        raw = [json.loads(line) for line in f]
    return [
        RetrievalCase(
            query=r["query"],
            relevant_doc_ids=r["relevant_doc_ids"],
            retrieved_doc_ids=r["retrieved_doc_ids"],
        )
        for r in raw
    ]

def test_retrieval_precision_at_3(retrieval_eval_set, retriever):
    # Populate retrieved_doc_ids from the live retriever
    live_cases = []
    for case in retrieval_eval_set:
        retrieved = retriever.retrieve(case.query, k=10)
        live_cases.append(RetrievalCase(
            query=case.query,
            relevant_doc_ids=case.relevant_doc_ids,
            retrieved_doc_ids=[r.id for r in retrieved],
        ))
    results = evaluate_retrieval(live_cases, k=3)
    assert results["mean_precision@3"] >= 0.70, (
        f"Retrieval precision@3 below threshold: {results['mean_precision@3']}"
    )

def test_no_critical_retrieval_failures(retrieval_eval_set, retriever):
    """Every P0 query must retrieve at least one relevant document."""
    p0_queries = [c for c in retrieval_eval_set if c.query in P0_QUERIES]
    for case in p0_queries:
        retrieved = retriever.retrieve(case.query, k=5)
        retrieved_ids = {r.id for r in retrieved}
        relevant = set(case.relevant_doc_ids)
        assert retrieved_ids & relevant, (
            f"P0 query retrieved zero relevant documents: '{case.query}'"
        )
```

---

## Common Pitfalls

### Pitfall 1: Evaluating Only the Final Answer
Testing the full pipeline end-to-end tells you whether quality is good or bad — not why. Always evaluate retrieval and generation stages independently so you know whether to fix the retriever or the generator.

### Pitfall 2: Fixed Retrieval Evaluation Set Not Updated After Index Changes
When document content changes (new policies, updated procedures), the relevance labels in your evaluation set become stale. A query that used to retrieve doc-A as highly relevant may now retrieve doc-B (the updated version). Update relevance labels whenever the document corpus changes significantly.

### Pitfall 3: Ignoring Context Length Impact
Very large retrieved contexts can degrade generation quality — the model loses focus on the most relevant parts. Test generation quality as a function of context size:

```python
def test_quality_degrades_gracefully_under_context_load(client, evaluator):
    baseline_context = "20 PT visits per year."
    padded_context = baseline_context + " " + ("Irrelevant padding. " * 500)

    short_output = client.invoke("How many PT visits?", context=baseline_context)
    long_output = client.invoke("How many PT visits?", context=padded_context)

    short_score = evaluator.run_embedding_check(short_output, baseline_context)
    long_score = evaluator.run_embedding_check(long_output, baseline_context)

    assert long_score >= short_score - 0.10, (
        f"Quality degraded significantly under context load: {short_score:.3f} → {long_score:.3f}"
    )
```

### Pitfall 4: Not Testing Retrieval Under Adversarial Queries
Queries specifically designed to confuse the retriever (semantic ambiguity, typos, cross-lingual input) should be part of the retrieval test set. They often reveal embedding model weaknesses invisible in clean test data.

---

## Advanced Techniques

### Reranker Evaluation

If your pipeline includes a reranker (cross-encoder after initial retrieval), evaluate it separately:

```python
from sentence_transformers import CrossEncoder

def evaluate_reranker(
    retriever,
    reranker_model: str,
    queries_with_labels: list[dict],
    initial_k: int = 20,
    final_k: int = 5,
) -> dict:
    reranker = CrossEncoder(reranker_model)
    results_before = []
    results_after = []

    for item in queries_with_labels:
        query = item["query"]
        relevant = set(item["relevant_doc_ids"])
        initial_docs = retriever.retrieve(query, k=initial_k)

        # Evaluate without reranking
        initial_ids = [d.id for d in initial_docs[:final_k]]
        p_before = precision_at_k(initial_ids, relevant, final_k)
        results_before.append(p_before)

        # Rerank and evaluate
        pairs = [(query, doc.content) for doc in initial_docs]
        scores = reranker.predict(pairs)
        reranked = [doc for _, doc in sorted(zip(scores, initial_docs), reverse=True)]
        reranked_ids = [d.id for d in reranked[:final_k]]
        p_after = precision_at_k(reranked_ids, relevant, final_k)
        results_after.append(p_after)

    import numpy as np
    return {
        f"precision@{final_k}_before_reranking": round(np.mean(results_before), 3),
        f"precision@{final_k}_after_reranking": round(np.mean(results_after), 3),
        "reranker_lift": round(np.mean(results_after) - np.mean(results_before), 3),
    }
```

---

## Tool Reference

### ragas
```bash
pip install ragas langchain-openai
```
Requires ragas >= 0.4.0 and `OPENAI_API_KEY`. The `datasets` package is no longer a required direct dependency — use `EvaluationDataset` / `SingleTurnSample` from `ragas` directly. For custom LLM backends, pass `llm=` to `evaluate()` using a `LangchainLLMWrapper`.

**Package location (v0.4.x+):** RAGAS moved to the `vibrantlabsai` organization on PyPI and GitHub in December 2025. `pip install ragas` still resolves to the correct package. If you pin via a git URL, update from `explodinggradients/ragas` to `vibrantlabsai/ragas`. The new API uses `EvaluationDataset` and `SingleTurnSample`; dictionary-based datasets are deprecated.

For multimodal RAG systems (pipelines that retrieve images alongside text), import the multimodal metrics:
```python
from ragas.metrics import MultiModalFaithfulness, MultiModalRelevance
```
These metrics accept `contexts` as a list of `ImageTextMessage` objects (Ragas v0.4+).

### sentence-transformers for retrieval evaluation
```bash
pip install sentence-transformers
```
For reranking evaluation: `pip install sentence-transformers[cross-encoder]`

### langchain for retriever abstraction
```bash
pip install langchain langchain-community
```
Provides a consistent interface for Chroma, Pinecone, Weaviate, OpenSearch, and other vector stores.

---

## References

- RAGAS paper — https://arxiv.org/abs/2309.15217
- Ragas metrics overview (metric types, multi-turn, AgentGoalAccuracy) — https://docs.ragas.io/en/stable/concepts/metrics/overview/
- Ragas migration guide (v0.4.x) — https://docs.ragas.io/en/stable/getstarted/migrate/
- Ragas GitHub (vibrantlabsai org, as of v0.4.0) — https://github.com/vibrantlabsai/ragas
- "Benchmarking Large Language Models in Retrieval-Augmented Generation" — https://arxiv.org/abs/2309.01431
- "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models" — https://arxiv.org/abs/2104.08663
- Sentence-Transformers for bi-encoder retrieval — https://www.sbert.net/docs/pretrained_models.html
- "Lost in the Middle: How Language Models Use Long Contexts" — https://arxiv.org/abs/2307.03172
