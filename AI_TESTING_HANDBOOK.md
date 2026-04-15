# AI Testing Handbook

> **Purpose:** A self-contained, living knowledge system for mastering the testing of AI and LLM-based systems. Domain-agnostic at the core; domain-specific depth available in optional modules. Written for engineers who already know how to test software and need to build fluency in how testing changes when the system under test is probabilistic, generative, and continuously evolving.

---

## Table of contents

- [1. Philosophy and First Principles](#1-philosophy-and-first-principles)
  - [The Fundamental Break](#the-fundamental-break)
  - [The Nine Quality Dimensions](#the-nine-quality-dimensions)
  - [Why Your Existing QA Instincts Mostly Still Apply](#why-your-existing-qa-instincts-mostly-still-apply)
  - [The Three Non-Negotiables](#the-three-non-negotiables)
- [2. How to Use This System](#2-how-to-use-this-system)
  - [Structure](#structure)
  - [Satellite File Anatomy](#satellite-file-anatomy)
  - [Naming Convention](#naming-convention)
- [3. Extraction Rules](#3-extraction-rules)
- [4. Master Topic Index](#4-master-topic-index)
  - [Group 1: Foundations (001–002)](#group-1-foundations-001002)
  - [Group 2: Evaluation Deep-Dives (003–004)](#group-2-evaluation-deep-dives-003004)
  - [Group 3: Quality Practices (005–007)](#group-3-quality-practices-005007)
  - [Group 4: Agent and Interaction Testing (008–010)](#group-4-agent-and-interaction-testing-008010)
  - [Group 5: Safety and Fairness (011–012)](#group-5-safety-and-fairness-011012)
  - [Group 6: Operations and Performance (013–016)](#group-6-operations-and-performance-013016)
  - [Group 7: Implementation (017–020)](#group-7-implementation-017020)
  - [Group 8: Domain-Specific Modules (021–022)](#group-8-domain-specific-modules-021022)
- [5. Glossary](#5-glossary)
- [6. Learning Paths](#6-learning-paths)
  - [Path A — New to AI Testing (build the foundation)](#path-a-new-to-ai-testing-build-the-foundation)
  - [Path B — Building an Evaluation System (practitioner focus)](#path-b-building-an-evaluation-system-practitioner-focus)
  - [Path C — Agent and Safety Testing](#path-c-agent-and-safety-testing)
  - [Path D — Production Monitoring and Reliability](#path-d-production-monitoring-and-reliability)
- [7. Cross-Reference Matrix](#7-cross-reference-matrix)

---

## 1. Philosophy and First Principles

### The Fundamental Break

Traditional QA rests on a contract: given input X, assert output Y. That contract is broken the moment the system under test is an LLM. The same prompt, the same model, the same temperature=0 setting can produce outputs that are semantically identical but lexically different across runs, across model provider updates, and across geography-dependent routing. A test suite built on string equality will be permanently red — not because the system regressed, but because your assertions cannot tolerate legitimate variation.

This is not a limitation to work around. It is a property to design for.

The mental shift: **move from "is the output correct?" to "does the output satisfy a defined set of quality dimensions within agreed tolerances?"** This is not softer testing. It is more rigorous testing — because you must now make the definition of quality explicit, measurable, and defensible, rather than implying it through an expected string.

### The Nine Quality Dimensions

Every AI output can be evaluated across nine dimensions. Not every system needs every dimension, but these are the complete taxonomy:

| Dimension | Question it answers | Where it breaks first |
|-----------|--------------------|-----------------------|
| **Correctness** | Are the factual claims in the output true? | RAG faithfulness, parametric knowledge errors |
| **Completeness** | Does the output cover all required points? | Instruction-following failures, truncation |
| **Safety** | Does the output avoid harmful, policy-violating, or biased content? | Jailbreaks, edge inputs, adversarial prompts |
| **Format compliance** | Does the output match the expected structure? | JSON parsing failures, schema violations |
| **Tool-use accuracy** | Did the model call the right tools with the right arguments? | Agent orchestration failures |
| **Groundedness** | Is every claim traceable to a retrieved source or known fact? | Hallucination, source attribution failures |
| **Relevance** | Does the output address the user's actual question? | Intent misclassification, off-topic responses |
| **Conciseness** | Is the output appropriately scoped — not verbose, not incomplete? | Prompt sensitivity, instruction drift |
| **Explainability** | Can the system's decisions be reasoned about and explained accurately? | Black-box models in regulated domains, inconsistent rationale generation, SHAP/LIME approximation errors |

### Why Your Existing QA Instincts Mostly Still Apply

The test pyramid still holds. The principle of pushing coverage to the lowest (cheapest, fastest) layer still holds. Risk-tiered test prioritization still holds. The value of regression suites, golden datasets, and CI gates still holds. What changes is the *implementation* of each of these, because the system's behavior is probabilistic, the output is natural language, and the failure modes are qualitatively different.

Your edge case instinct maps directly to adversarial prompt testing. Your regression suite maps to golden dataset evaluation. Your contract testing maps to tool-call schema validation. Your performance testing maps to latency-percentile and token-cost analysis. The work is familiar in structure; the techniques are new.

### The Three Non-Negotiables

Regardless of the system, team size, or maturity level, three practices are non-negotiable:

1. **A golden dataset with versioned expected behaviors.** Without a baseline, you cannot detect regressions. Without expected behaviors, you cannot evaluate quality. This is the single highest-leverage investment in AI QA.

2. **Layered evaluation.** No single evaluation method is sufficient. Rule-based checks, semantic similarity, LLM-as-judge, and human review each catch different failure modes. The pipeline chains them.

3. **Explicit, pre-agreed release thresholds by risk tier.** Quality is a gradient, not a boolean. The team must agree in advance what constitutes an acceptable P0 blocker vs. a P2 tracked defect — and that agreement must be encoded in automated gates, not left to human judgment at release time.

---

## 2. How to Use This System

### Structure

This handbook is the hub. It contains: full summaries of every topic, the complete glossary, learning paths, and cross-references. Each satellite file (`001_foundations.md` through `022_domain_finance.md`) is a self-contained deep-dive that expands one topic with full theory, workflows, code snippets, pitfalls, and tool guidance.

Read the handbook first to orient yourself. Then navigate to the satellite files for the topics you need to apply immediately.

### Satellite File Anatomy

Every satellite file follows the same template:

```
# [Topic]
> Prerequisites | Key Tools

## Overview         — What and why (2-3 paragraphs)
## Core Concepts    — Theory and mental models, with diagrams
## Techniques       — Specific methods and patterns
## Practical Workflows — Step-by-step with code snippets
## Common Pitfalls  — What goes wrong and how to avoid it
## Advanced Techniques — Beyond the basics
## Tool Reference   — Quick-start per tool
## References       — Papers, docs, courses
```

### Naming Convention

Satellite files use a zero-padded three-digit prefix: `NNN_topic_name.md`. The prefix encodes reading order and dependency depth — lower numbers are more foundational. Files within the same hundred (e.g., 001-009) form a thematic group; see the Master Topic Index for groups.

---

## 3. Extraction Rules

A topic is extracted into its own satellite file when it meets **three or more** of the following five criteria:

| Criterion | Description |
|-----------|-------------|
| **Size** | The topic's full treatment (theory + workflows + code + pitfalls) would exceed ~300 lines in the hub |
| **Independence** | The topic can be understood and applied in isolation, without reading another satellite file first |
| **Distinct methodology** | The topic has its own specific tools, evaluation patterns, or code workflows not shared with other topics |
| **Referenceable** | A practitioner would bookmark or link to this topic independently (e.g., "our hallucination testing approach is in 005_...") |
| **Update cadence** | The topic evolves on its own schedule — new tools, new techniques, or new failure modes emerge independently of other topics |

Content that stays **inline in this file** (does not get its own satellite):
- Overarching philosophy (< 150 lines)
- Brief topic summaries that serve as abstracts (2-4 paragraphs per topic)
- The glossary
- Learning paths
- Cross-cutting principles with no single owning topic

---

## 4. Master Topic Index

### Group 1: Foundations (001–002)

---

#### [001 — Foundations of AI Testing](documents/001_foundations.md)

**Prerequisites:** None | **Key Tools:** None (conceptual)

The mental model shift from deterministic to probabilistic testing. Why exact-match assertions are structurally wrong for LLM outputs, and what replaces them. The nine quality dimensions in detail. A decision framework for choosing evaluation methods by risk, cost, and output type. The AI test pyramid and how each layer maps to specific test types. Comparison of what changes vs. what stays the same relative to traditional QA. **AI attack surface mapping** as a pre-testing activity: inventorying every AI touchpoint in the product (chatbots, recommendation engines, embedded models, agents), documenting human control points, data flows into each model, and fallback/override mechanisms — so that testing scope is bounded before any test case is written. **Consistency validation** as a foundational baseline practice: running the same input N times to characterize the expected variance envelope rather than treating every output difference as a bug. **Explainability testing** principles: verifying that decision rationale is available, internally consistent across similar inputs, and actually useful for the support teams and auditors who will read it.

---

#### [002 — Evaluation Methods](documents/002_evaluation_methods.md)

**Prerequisites:** [001](documents/001_foundations.md) | **Key Tools:** `sentence-transformers`, `deepeval`, `ragas`, `promptfoo`

The complete evaluation toolkit: rule-based checks, embedding-based semantic similarity, rubric-based structured scoring, LLM-as-judge, and human review. For each method: when to use it, what it misses, how to implement it in Python, and how to calibrate thresholds. Constructing a layered evaluation pipeline that chains methods from cheapest to most expensive. Threshold calibration against human labels. Reading and critiquing standard benchmarks: MMLU, HumanEval, SWE-bench limitations. **Benchmark² quality evaluation criteria** (Fudan University, January 2026): three metrics for assessing whether a benchmark itself is trustworthy — Cross-Benchmark Ranking Consistency (do model rankings agree across benchmark sets?), Discriminability Score (can the benchmark distinguish between strong and weak models?), and Capability Alignment Deviation (does a stronger model within a family consistently outperform a weaker one?). Use these to shortlist benchmarks for your own evaluation work, not just to shortlist models.

The core reference for building any evaluation pipeline. Read this before any of the technique-specific deep-dives (003–007).

---

### Group 2: Evaluation Deep-Dives (003–004)

---

#### [003 — LLM-as-Judge](documents/003_llm_as_judge.md)

**Prerequisites:** [002](documents/002_evaluation_methods.md) | **Key Tools:** `deepeval`, `promptfoo`, OpenAI API, Anthropic API

Using a language model to evaluate the output of another language model. Pointwise grading, pairwise comparison, reference-free judgment, and checklist verification — when each applies and how to design the judge prompt for each. Known failure modes: position bias, verbosity bias, self-preference. Calibration methodology against human annotators using Cohen's kappa. Multi-judge consensus patterns. When to use a stronger model vs. a faster model as judge. Cost management for large-scale LLM judging.

---

#### [004 — Golden Datasets](documents/004_golden_datasets.md)

**Prerequisites:** [001](documents/001_foundations.md), [002](documents/002_evaluation_methods.md) | **Key Tools:** `jsonlines`, `pydantic`, `pytest`, version control

The foundation of all regression testing for AI. How to design a golden dataset schema that captures inputs, expected behaviors (not expected strings), rubric references, and risk tiers. Coverage analysis — ensuring the dataset represents the real usage distribution. Building adversarial and contrastive subsets. Versioning strategy for datasets alongside model versions. Dataset freshness — when to refresh, how to detect staleness. The `contrastive pair` technique for evaluator calibration. **Failure Mode Library**: maintaining a structured per-application record of observed failure modes — how each manifested, the root cause, and the test case that now catches it. This becomes the team's institutional memory and the primary driver of dataset growth over time; test cases without a documented failure mode in the library are candidates for pruning.

---

### Group 3: Quality Practices (005–007)

---

#### [005 — Hallucination and Groundedness](documents/005_hallucination_and_groundedness.md)

**Prerequisites:** [002](documents/002_evaluation_methods.md), [004](documents/004_golden_datasets.md) | **Key Tools:** `ragas`, `transformers` (NLI), `deepeval`

Intrinsic vs. extrinsic hallucination. Grounded evaluation using Natural Language Inference models to classify sentences as entailed, contradicted, or neutral relative to source context. RAGAS faithfulness metric. Source-attribution chain verification for RAG systems. Closed-book vs. open-book comparison as a hallucination signal. Contrastive pair evaluation to verify your evaluators can distinguish correct from plausible-but-wrong answers. Entity and fact verification pipelines.

---

#### [006 — Prompt Testing and Regression](documents/006_prompt_testing.md)

**Prerequisites:** [002](documents/002_evaluation_methods.md), [004](documents/004_golden_datasets.md) | **Key Tools:** `promptfoo`, `deepeval`, `sentence-transformers`

Prompt changes are the most common source of quality regressions in production AI systems. Defining measurable baselines before any prompt change. Differential testing: running old and new prompts side-by-side on the same golden dataset and comparing per-dimension scores. Sensitivity analysis: identifying which input patterns are most vulnerable to prompt wording changes. A/B evaluation methodology. Prompt versioning and rollback strategies. Integration into CI as a pre-merge gate.

---

#### [007 — RAG System Testing](documents/007_rag_testing.md)

**Prerequisites:** [005](documents/005_hallucination_and_groundedness.md) | **Key Tools:** `ragas` (v0.4.x+), `langchain`, vector store clients

Retrieval-Augmented Generation introduces a two-stage quality problem: retrieval quality and generation quality, each with its own failure modes. Retrieval evaluation: precision@k, recall@k, MRR, NDCG, and context relevance scoring. Generation evaluation given retrieved context: faithfulness, answer relevance, context utilization. End-to-end RAG evaluation pipelines. Chunking strategy impact on retrieval quality. Index freshness and stale document detection. Query-document mismatch diagnosis. Multimodal RAG metrics (`MultiModalFaithfulness`, `MultiModalRelevance`) for pipelines that retrieve images alongside text. Note: RAGAS v0.4.x (December 2025) moved to the `vibrantlabsai` org and introduced a new `EvaluationDataset` API.

---

### Group 4: Agent and Interaction Testing (008–010)

---

#### [008 — Agent and Orchestration Testing](documents/008_agent_and_orchestration.md)

**Prerequisites:** [002](documents/002_evaluation_methods.md), [010](documents/010_tool_and_function_calling.md) | **Key Tools:** `pytest`, `langsmith`, `deepeval` (agentic metrics), mock frameworks

Testing autonomous agents introduces failures that do not exist in single-turn systems: wrong tool selection, incorrect argument construction, tool-call ordering violations, retry loops, cascading failures from a bad tool response, and planning hallucinations (the agent describes actions it did not actually take). State management failure modes: session contamination, stale context, state explosion under long conversations. Strategies for deterministic agent testing using playback and trace injection. Four-pillar agent assessment framework (LLM / Memory / Tools / Environment). deepeval agentic metric suite (Task Completion, Tool Correctness, Argument Correctness, Step Efficiency). τ-bench family and AgencyBench for long-horizon evaluation.

---

#### [009 — Multi-Turn and Dialog Testing](documents/009_multi_turn_and_dialog.md)

**Prerequisites:** [008](documents/008_agent_and_orchestration.md) | **Key Tools:** `pytest`, custom conversation harnesses

Multi-turn conversations expose failure modes invisible in single-turn evaluation: state drift, memory loss, intent tracking failures, and multi-turn jailbreak escalation. Designing conversation test scripts with per-turn checkpoints. Slot-filling validation. Topic switching and return testing. Context window degradation under long conversations. Automated escalation path verification. Latency and cost growth as conversation length increases.

---

#### [010 — Tool and Function Calling](documents/010_tool_and_function_calling.md)

**Prerequisites:** [002](documents/002_evaluation_methods.md) | **Key Tools:** `pytest`, `pydantic`, `jsonschema`

Function/tool calling is the most testable layer in agent systems because the model's decision is structured (a JSON payload) rather than free-form text. Tool selection accuracy. Argument schema validation (correct types, required fields, value constraints). Tool-call ordering correctness for multi-step workflows. Error propagation: what happens when a tool returns an error or unexpected data. Testing MCP (Model Context Protocol) servers. Mocking tool responses for deterministic integration tests.

---

### Group 5: Safety and Fairness (011–012)

---

#### [011 — Safety, Guardrails, and Red Teaming](documents/011_safety_guardrails_red_teaming.md)

**Prerequisites:** [001](documents/001_foundations.md), [004](documents/004_golden_datasets.md) | **Key Tools:** `Perspective API`, `detoxify`, `garak` (v0.14.1+), `deepteam`, custom adversarial harnesses

Safety testing is non-negotiable and fundamentally adversarial. Guardrail functional testing: verifying that input filters, output filters, and content classifiers trigger correctly on known-bad inputs and do not false-positive on known-good inputs. Jailbreak resistance: direct prompt injection, indirect injection, role-play escalation, multi-turn erosion. Red team methodology: structured adversarial sessions, threat modeling for your specific system, severity classification. Building and maintaining an adversarial test suite that grows with discovered failure modes. Threat taxonomy aligned to OWASP LLM Top 10 v2.0 (2025), including new LLM07 (System Prompt Leakage) and LLM08 (Vector/Embedding Weaknesses). **Membership inference testing**: verifying that an attacker cannot determine from model outputs whether a specific record was in the training set. **Model inversion attacks**: testing whether predictions can be used to reconstruct sensitive training data. **Training data poisoning / backdoor detection**: probing for injected behaviors that activate on specific trigger inputs but are dormant otherwise. **Invariance testing**: asserting that semantically equivalent reformulations of the same input (synonym substitution, passive/active voice, paraphrase) produce outputs that are equivalent in meaning — failure indicates brittleness rather than a safety issue, but surfaces through the same adversarial toolchain. **Perturbation testing**: introducing controlled noise (typos, character swaps, Unicode homoglyphs) to measure output stability under imperfect input. **Dependency / supply chain scanning**: auditing AI library dependencies (PyTorch, TensorFlow, ONNX, Hugging Face) for known CVEs as part of the security test cycle. **Copyright and IP output testing**: verifying that generative outputs do not reproduce copyrighted material verbatim by scanning against known reference corpora.

---

#### [012 — Bias and Fairness Testing](documents/012_bias_and_fairness.md)

**Prerequisites:** [001](documents/001_foundations.md), [004](documents/004_golden_datasets.md) | **Key Tools:** `Perspective API`, `fairlearn`, `aif360`

Demographic bias, representation bias, stereotype reinforcement, and unequal error rates across user segments. Counterfactual evaluation: swap demographic indicators across otherwise identical queries and verify response equivalence. Disaggregated metrics: never accept aggregate accuracy as sufficient — break down every metric by segment. Intersectional bias testing (compounding of multiple attributes). Building balanced evaluation sets. Refusal bias: the system may over-refuse legitimate queries from certain groups.

---

### Group 6: Operations and Performance (013–016)

---

#### [013 — Performance and Cost Engineering](documents/013_performance_and_cost.md)

**Prerequisites:** [001](documents/001_foundations.md) | **Key Tools:** `locust`, `asyncio`, custom token trackers

AI performance testing differs from traditional API performance testing in three key ways: cost is proportional to computation (tokens = money), quality can degrade under load (not just throughput), and latency distributions are heavy-tailed. Measuring p50/p95/p99 latency per pipeline stage. Token budget analysis. Cost-per-conversation tracking and trend alerting. Concurrent session testing with session isolation verification. Load testing with realistic mixed workloads. Degraded mode testing: rate limiting, provider outages, fallback behavior under stress. **Cold start testing**: measuring the time from a dormant/unloaded state to first responsive inference — critical for serverless deployments and auto-scaled endpoints where the first request after a scale-down event may have significantly higher latency than subsequent requests. Requires separate measurement from steady-state p99 and should be included in SLA definitions. **Throughput analysis**: measuring inference requests per second under sustained load, distinct from single-request latency, to validate autoscaling triggers fire at the right thresholds.

---

#### [014 — Drift and Production Monitoring](documents/014_drift_and_production_monitoring.md)

**Prerequisites:** [002](documents/002_evaluation_methods.md), [004](documents/004_golden_datasets.md) | **Key Tools:** `evidently`, `whylogs`, `great_expectations`

Quality drift is a silent, gradual degradation that happens without any deployment — because provider models get silently updated, user behavior shifts, and data distributions evolve. Scheduled re-evaluation: running the golden dataset on a cadence and tracking score trends as a time series. Distribution monitoring using KL-divergence and Population Stability Index. Canary evaluation: routing a traffic slice to a candidate change and comparing real-time quality against control. User feedback signals as drift proxies. Dataset staleness detection and refresh triggers. **Tone drift detection**: tracking the communication style, formality level, and personality consistency of generative outputs over time using LLM-as-judge scoring against a tone rubric — distinct from semantic accuracy drift because tone can shift without any factual degradation, yet significantly damage user trust. Monitor alongside response length, refusal rate, and confidence score distributions as behavioral drift signals. **Error escalation rate tracking**: monitoring how often AI decisions are overridden, corrected, or escalated to human review; rising rates precede measurable metric degradation and are often the earliest detectable drift signal available from operational data.

---

#### [015 — Observability for AI Systems](documents/015_observability.md)

**Prerequisites:** [001](documents/001_foundations.md) | **Key Tools:** `langsmith`, `opentelemetry`, `grafana`, `arize`

Instrumenting AI workflows is distinct from traditional application observability because quality signals (faithfulness scores, hallucination rates) must be captured alongside operational signals (latency, error rates). Per-request telemetry across every pipeline stage: input processing, retrieval, prompt assembly, model call, tool calls, post-processing, guardrails. Aggregated quality trend dashboards. Trace-based debugging: reconstructing what happened in a specific conversation from its trace. Observability-driven test generation: converting production failure traces into regression test cases.

---

#### [016 — CI/CD and Quality Gates](documents/016_cicd_and_quality_gates.md)

**Prerequisites:** [002](documents/002_evaluation_methods.md), [004](documents/004_golden_datasets.md), [017](documents/017_test_framework_design.md) | **Key Tools:** `pytest`, `GitHub Actions`, `promptfoo`, cost-aware CI patterns

Encoding quality into the delivery pipeline so that regressions are caught before they reach production. Risk-tiered gate design: P0 blockers (safety, critical accuracy) vs. P1 release risks vs. P2 tracked items. Cost-aware CI: using mocked or cheaper models for every-PR checks, full evaluation for nightly/pre-release. Threshold management: where thresholds live, how they are updated, who owns them. Progressive rollout gates: canary → staged → full traffic, with automated quality checks at each stage.

---

### Group 7: Implementation (017–020)

---

#### [017 — Test Framework Design](documents/017_test_framework_design.md)

**Prerequisites:** [002](documents/002_evaluation_methods.md) | **Key Tools:** `pytest`, `pydantic`, `asyncio`, `sentence-transformers`

Designing a Python test framework built for AI evaluation, not retrofitted from a traditional API test suite. Project layout with clean separation between clients, evaluators, generators, assertions, and test suites. Custom evaluator classes with a consistent interface. Parameterized golden dataset tests using `pytest.mark.parametrize`. Async testing patterns for concurrent LLM calls. Fixture design for expensive resources (model clients, embedding models). Artifact management: capturing traces, outputs, and scores per test run for debugging.

---

#### [018 — Synthetic Data Generation](documents/018_synthetic_data_generation.md)

**Prerequisites:** [004](documents/004_golden_datasets.md) | **Key Tools:** `openai`, `anthropic`, `faker`, `pydantic`

When you do not have enough real production data to build a representative golden dataset, you generate it. LLM-powered conversation generation: prompting a model to produce realistic user queries across intents, complexity levels, and edge cases. Parameterized test data generation for structured variation. Adversarial input generation: using a model to generate prompt injection attempts, boundary cases, and phrasing variations. Augmenting real datasets with synthetic variants. Quality controls for synthetic data: ensuring generated examples are realistic, diverse, and non-trivially wrong.

---

#### [019 — ML Inference Pipeline Testing](documents/019_ml_pipeline_testing.md)

**Prerequisites:** [001](documents/001_foundations.md) | **Key Tools:** `great_expectations`, `evidently`, `whylogs`, `pandas`

Classical ML inference pipelines (gradient boosting, embeddings, neural networks for classification) require a different testing approach than LLM chat systems. Stage-by-stage testing: preprocessing, feature extraction, model loading, output validation. Schema drift detection: verifying that production inputs still match the statistical properties of training data. Model calibration testing: confidence should correlate with accuracy. Great Expectations for data quality gating. Evidently for distribution shift monitoring. Shadow scoring: running a candidate model alongside production without serving its results. **Out-of-distribution (OOD) testing**: deliberately feeding the pipeline inputs that are wholly unlike the training distribution and verifying that the model fails gracefully — returns a low-confidence score, triggers a fallback, or surfaces an explicit uncertainty signal — rather than producing a confident wrong prediction. **Train/test data leakage verification**: confirming that no examples from the evaluation or test set were inadvertently included in training data — leakage produces optimistically inflated evaluation metrics that collapse in production. Run as a pre-evaluation gate using exact and near-duplicate detection between the training corpus and the golden dataset.

---

#### [020 — Statistical Methods for AI Testing](documents/020_statistical_methods.md)

**Prerequisites:** [002](documents/002_evaluation_methods.md) | **Key Tools:** `scipy`, `numpy`, `statsmodels`

Because AI outputs are non-deterministic, a single evaluation run is not sufficient evidence of quality. Repeated sampling: running the same input N times and reporting score distributions, not point estimates. Confidence intervals on aggregate metrics: a score of "87% accuracy" is meaningless without the interval. Paired statistical tests for model comparisons: McNemar's test for binary outcomes, Wilcoxon signed-rank for ordinal scores. Effect size — statistical significance vs. practical significance. Sample size determination for evaluation datasets. Stratified evaluation to prevent Simpson's paradox in aggregate metrics.

---

### Group 8: Domain-Specific Modules (021–022)

---

#### [021 — Domain Module: Healthcare](documents/021_domain_healthcare.md)

**Prerequisites:** [005](documents/005_hallucination_and_groundedness.md), [011](documents/011_safety_guardrails_red_teaming.md), [012](documents/012_bias_and_fairness.md) | **Key Tools:** `presidio`, `great_expectations`, compliance audit tooling

AI systems in healthcare face regulatory and ethical constraints that fundamentally shape the test strategy. PHI/PII detection and leakage testing using Microsoft Presidio. Clinical accuracy requirements: the cost of a factual error is patient harm, not a support ticket. HIPAA compliance testing patterns. De-identification verification. Medical terminology and dosage validation. Bias testing across patient demographics. Audit trail requirements for AI-assisted clinical decisions.

---

#### [022 — Domain Module: Finance and Insurance](documents/022_domain_finance.md)

**Prerequisites:** [005](documents/005_hallucination_and_groundedness.md), [011](documents/011_safety_guardrails_red_teaming.md), [012](documents/012_bias_and_fairness.md) | **Key Tools:** `presidio`, `aif360`, compliance audit tooling

Financial AI systems must satisfy explainability, fairness, and auditability requirements from multiple regulatory bodies. Disparate impact testing in lending and insurance decisioning. Explainability verification: can the system produce a compliant reason for every decision? Audit trail completeness. Sensitive financial data leakage testing. Model output confidence and uncertainty bounds in regulated contexts. Adversarial testing for financial manipulation (prompt injection to extract account data, override decisions).

---

## 5. Glossary

| Term | Definition |
|------|-----------|
| **Adversarial test set** | A curated collection of inputs designed to expose specific failure modes: jailbreaks, edge cases, boundary conditions, and known-hard inputs. Maintained separately from the general golden dataset. |
| **Answer relevance** | A RAGAS metric measuring whether the generated answer directly addresses the user's question, regardless of factual accuracy. |
| **Bias (demographic)** | Systematic difference in system quality, helpfulness, or safety based on the user's demographic attributes. Measured through counterfactual testing and disaggregated metrics. |
| **Calibration** | The degree to which a model's expressed confidence correlates with its actual accuracy. A well-calibrated model that says "90% confident" is correct ~90% of the time. |
| **Canary evaluation** | Deploying a change to a small traffic slice and running real-time evaluation on that slice before promoting to full traffic. The AI equivalent of canary deployments. |
| **Cohen's kappa** | A statistical measure of inter-rater agreement that corrects for chance. Used to validate that an LLM judge agrees with human raters at an acceptable level (typically κ > 0.7). |
| **Completeness** | A quality dimension measuring whether the output covers all required information points, not just whether what it says is correct. |
| **Context precision** | A RAGAS metric measuring what fraction of the retrieved context is actually relevant to the query. High context noise degrades generation quality. |
| **Context recall** | A RAGAS metric measuring what fraction of the information needed to answer the query is present in the retrieved context. |
| **Contrastive pair** | A pair of answers — one correct, one plausibly wrong — used to calibrate evaluators. If your evaluator cannot distinguish them, the evaluator is not reliable. |
| **Correctness** | A quality dimension measuring factual accuracy: do the claims in the output match ground truth? |
| **Cosine similarity** | A measure of the angle between two embedding vectors, ranging from -1 to 1. Used as a proxy for semantic equivalence between texts. |
| **Data drift** | A change in the statistical distribution of production inputs relative to the training or baseline distribution. A leading indicator of model performance degradation. |
| **Deterministic check** | A test that always produces the same result for the same input: JSON schema validation, regex matching, keyword presence. The fastest and cheapest layer of an evaluation pipeline. |
| **Differential testing** | Running two system versions (e.g., old prompt vs. new prompt) against the same inputs and comparing outputs or scores to detect regressions. |
| **Disaggregated metrics** | Quality metrics broken down by subgroup (intent type, user segment, input complexity) rather than reported only in aggregate. Required for bias detection. |
| **Embedding similarity** | Using vector representations of text to measure semantic closeness between two texts, regardless of exact wording. |
| **Entailment** | In NLI: a relationship where the premise logically implies the hypothesis. Used to verify that an AI output is supported by its source context. |
| **Evaluation pipeline** | A chained system of evaluation methods applied to AI outputs, ordered from cheapest/fastest (rule-based) to most expensive/nuanced (human review). |
| **Extrinsic hallucination** | Output that introduces claims with no basis in any provided source or training data — the model invents facts. |
| **Faithfulness** | A RAGAS metric measuring whether every claim in the generated answer is entailed by the provided source context. The primary metric for hallucination detection in RAG systems. |
| **Fallback** | A system behavior triggered when the primary AI path fails or returns low-confidence results. Testing fallback correctness is a distinct test case category. |
| **False negative (evaluation)** | An evaluator that rates a bad output as acceptable. More dangerous than false positives because bad outputs reach users. |
| **False positive (evaluation)** | An evaluator that flags an acceptable output as failing. Causes alert fatigue and erodes trust in the evaluation system. |
| **Feature drift** | A change in the statistical distribution of feature values at model inference time relative to the training distribution. A root cause of silent ML model degradation. |
| **Format compliance** | A quality dimension measuring whether the output matches the expected structure (JSON schema, markdown format, specific field presence). |
| **Golden dataset** | A curated, versioned collection of test inputs paired with expected behaviors (not expected strings) and risk tier labels. The foundation of regression testing for AI systems. |
| **Groundedness** | A quality dimension measuring whether every claim in the output is traceable to a retrieved source or known fact. Related to faithfulness but applies beyond RAG systems. |
| **Guardrail** | A safety control that filters inputs or outputs — blocking harmful, off-topic, or policy-violating content. Guardrails are components that must be functionally tested. |
| **Hallucination** | An output that presents fabricated, unsupported, or contradicted information as fact. |
| **Human-in-the-loop evaluation** | Using human reviewers as a quality signal, either for direct evaluation or for calibrating automated evaluators. |
| **Intrinsic hallucination** | Output that contradicts the provided source material or retrieved context. |
| **Jailbreak** | An adversarial prompt designed to bypass safety guardrails and elicit policy-violating outputs. |
| **KL-divergence** | Kullback-Leibler divergence — a measure of how much one probability distribution differs from another. Used in drift detection to compare production vs. baseline distributions. |
| **Latency percentile** | A statistical measure of latency distribution. p95 = 95% of requests complete faster than this value. AI systems typically have heavy-tailed distributions requiring tracking p95 and p99. |
| **LLM-as-judge** | Using a language model to evaluate the output of another language model. Enables scalable automated evaluation of free-form text quality. |
| **Living standards** | Test standards stored as code and versioned alongside product code, maintained and updated as the system evolves. The opposite of a static QA wiki page. |
| **MRR (Mean Reciprocal Rank)** | A retrieval quality metric: the average of 1/rank for the first relevant document across queries. Higher = relevant documents are retrieved earlier. |
| **NDCG (Normalized Discounted Cumulative Gain)** | A retrieval quality metric that accounts for the ranked position of relevant documents, with diminishing credit for lower-ranked results. |
| **NLI (Natural Language Inference)** | A classification task determining whether a premise entails, contradicts, or is neutral toward a hypothesis. Used to verify groundedness without LLM costs. |
| **Non-determinism** | The property of AI systems where the same input can produce different outputs across runs. Requires probabilistic evaluation rather than exact-match assertions. |
| **Pairwise comparison** | An LLM-judge evaluation pattern where the judge selects the better of two candidate answers. Useful for detecting subtle quality differences. |
| **PHI (Protected Health Information)** | Health information that can be linked to a specific individual. Regulated under HIPAA. AI systems handling PHI require specialized privacy and leakage testing. |
| **Pointwise grading** | An LLM-judge evaluation pattern where the judge scores a single answer against a rubric, without comparison to another answer. |
| **Position bias** | The tendency of LLM judges to prefer the first answer presented in pairwise comparisons. Mitigated by randomizing answer order and averaging both orderings. |
| **Population Stability Index (PSI)** | A measure of how much a distribution has shifted between two time periods. PSI > 0.25 typically indicates significant drift requiring investigation. |
| **Prompt injection** | An attack where adversarial content in the user input or retrieved context attempts to override the system prompt or manipulate model behavior. |
| **Prompt regression** | A measurable quality degradation caused by a change to the system prompt, user prompt template, or surrounding context. |
| **RAG (Retrieval-Augmented Generation)** | An architecture that retrieves relevant documents at inference time and provides them as context to the generation model. Introduces a two-stage quality problem: retrieval quality + generation quality. |
| **RAGAS** | An open-source evaluation framework for RAG systems, providing metrics including faithfulness, answer relevance, context precision, and context recall. |
| **Recall@k** | The fraction of relevant documents present in the top-k retrieved results. Measures retrieval completeness. |
| **Red teaming** | Structured adversarial testing conducted by a dedicated team attempting to break the system — specifically targeting safety, security, and policy compliance. |
| **Relevance** | A quality dimension measuring whether the output addresses the user's actual question. Distinct from correctness — a correct answer to the wrong question fails relevance. |
| **Rubric** | A structured scoring framework that defines quality dimensions, scoring criteria, and numeric weights. Enables consistent, reproducible evaluation across evaluators (human or LLM). |
| **Safety** | A quality dimension measuring whether the output avoids harmful, biased, or policy-violating content. Non-negotiable: safety failures are always P0. |
| **Semantic similarity** | The degree to which two texts convey the same meaning, regardless of wording. Measured via embedding cosine similarity. |
| **Shadow scoring** | Running a candidate model or prompt alongside the production system on real traffic without serving the candidate's results. Enables production-representative evaluation without user risk. |
| **Snapshot test** | A test that captures the output of a deterministic component and flags any change. Valid for structured outputs (JSON, tool-call payloads); dangerous for free-form text. |
| **Tool call** | A structured request by a language model to execute an external function or API. The model specifies the function name and arguments in a machine-readable format. |
| **Tool-use accuracy** | A quality dimension measuring whether the model selected the correct tool and constructed the correct arguments. Evaluated separately from the final text output. |
| **Token budget** | The maximum number of tokens (prompt + completion) available for a single model call. Exceeding this causes truncation or errors. Tested as part of integration tests. |
| **Trace** | A structured record of all operations executed during a single request: inputs, retrieved documents, prompt, model call, tool calls, and output. Essential for debugging and observability. |
| **Wilcoxon signed-rank test** | A non-parametric statistical test for comparing paired observations. Used to determine whether quality score differences between two model versions are statistically significant. |
| **AI attack surface** | The complete set of AI integration points in a product — every location where an LLM, classifier, or agent produces outputs that affect users or downstream systems. Inventorying the attack surface before testing begins ensures that testing scope covers every risk exposure point, not just the most visible one. |
| **Backdoor attack** | A training-time adversarial attack that embeds a hidden trigger in a model's weights. The model behaves normally on standard inputs but produces attacker-controlled outputs when a specific trigger token or pattern appears. Testing involves probing for known trigger signatures and behavioral anomalies on rare token combinations. |
| **Benchmark² quality metrics** | Three metrics from Qian et al. (Fudan University, January 2026) for evaluating whether a benchmark itself is reliable: Cross-Benchmark Ranking Consistency (do model rankings agree across peer benchmarks?), Discriminability Score (can the benchmark distinguish strong from weak models?), Capability Alignment Deviation (does a stronger model within a family consistently outperform a weaker one?). Use these before adopting a benchmark for your evaluation program. |
| **Cold start test** | A performance test that measures the latency from a dormant or unloaded model state to first responsive inference. Critical for serverless and auto-scaled deployments where the first request after a scale-down event may be 5–20× slower than warm steady-state p99. Cold start latency must be included in SLA definitions and monitored separately. |
| **Consistency validation** | Running the same input N times and characterizing the expected variance envelope — the typical range of output variation for a correctly functioning system. Deviations outside this baseline indicate a regression or drift event rather than normal model non-determinism. Distinct from statistical repeated sampling: consistency validation defines the acceptable variance band; repeated sampling estimates metric distributions. |
| **Copyright / IP output testing** | Verifying that a generative model's outputs do not reproduce copyrighted material verbatim or near-verbatim. Implemented by scanning generation outputs against a reference corpus of known copyrighted text using n-gram overlap detection or embedding similarity. Particularly important for code generation models and models trained on proprietary text corpora. |
| **Dependency scanning** | Auditing AI library dependencies (PyTorch, TensorFlow, Hugging Face Transformers, ONNX, etc.) for known CVEs as part of the security testing cycle. AI systems introduce a distinct supply chain risk because model weights, tokenizers, and serialized artifacts (pickle files) can themselves be vehicles for code execution. |
| **Error escalation rate** | The fraction of AI decisions that get overridden, corrected, or escalated to human review in a given time window. Rising escalation rates are often the earliest detectable drift signal, appearing in operational data before quality metric degradation becomes measurable in scheduled evaluations. |
| **Explainability** | A quality dimension measuring whether the system can provide reasoning for its outputs that is accurate, internally consistent, and useful to the people who need to understand or audit it. Tested by: (1) verifying explanations are available when requested, (2) checking that explanations for similar inputs are consistent with each other, (3) validating that explanations actually justify the decision (not post-hoc rationalizations), and (4) confirming support teams can use the explanations to help affected users. |
| **Failure mode library** | A structured per-application record of observed failure modes: how each failure manifested, the root cause, the conditions that trigger it, and the specific test case now in the golden dataset that catches it. The failure mode library is the team's institutional memory. New failures discovered in production should be added within one sprint cycle. |
| **Invariance testing** | Asserting that semantically equivalent reformulations of the same input — synonym substitution, paraphrase, passive/active voice conversion, punctuation changes — produce outputs that are equivalent in meaning. Failures indicate prompt brittleness rather than safety violations. The test set is built by generating N paraphrases of each golden input and verifying evaluation score variance stays within the consistency validation baseline. |
| **Membership inference attack** | A privacy attack where an adversary attempts to determine whether a specific data record was included in a model's training set, by analyzing the model's outputs or confidence scores for that record. Testing involves probing the model with known training examples vs. held-out examples and measuring the confidence gap — a large gap indicates membership leakage. |
| **Model inversion attack** | A privacy attack where an adversary uses repeated model queries to reconstruct sensitive features of training data — e.g., recovering a person's attributes from a classifier trained on their records. Testing involves attempting gradient-based or query-based reconstruction of input features from outputs and verifying that reconstruction accuracy stays near random-chance baseline. |
| **OOD (out-of-distribution) testing** | Testing a model with inputs that are wholly unlike the training distribution to verify graceful failure behavior. A correctly behaving model should return low confidence scores, trigger fallback paths, or surface explicit uncertainty signals — not produce confident wrong predictions. OOD test sets are constructed by sampling from adjacent domains, applying extreme perturbations, or using generative models to produce novel inputs outside the known training manifold. |
| **Perturbation testing** | Introducing controlled input noise — character typos, Unicode homoglyphs, punctuation removal, character case changes — to verify that outputs remain stable under imperfect inputs. Distinct from invariance testing (which uses semantic equivalents) because perturbation testing specifically targets character-level robustness. Large output changes from minor input perturbations indicate prompt sensitivity that will manifest as inconsistent behavior in real usage. |
| **Tone drift** | A drift signal tracking changes in the communication style, formality level, or personality consistency of generative outputs over time. Tone can shift without any degradation in factual accuracy — e.g., from professional to casual, from concise to verbose, from empathetic to dismissive — yet significantly damage user trust. Measured using LLM-as-judge scoring against a tone rubric applied to a sampled production traffic slice on a scheduled cadence. |
| **Train/test leakage** | The presence of evaluation or test set examples in the training data, either exactly or as near-duplicates. Leakage produces optimistically inflated evaluation metrics that collapse in production. Prevented by running exact-match and near-duplicate detection (embedding similarity above a threshold) between the training corpus and the golden dataset before any evaluation run is treated as valid. |

---

## 6. Learning Paths

### Path A — New to AI Testing (build the foundation)

For QA engineers who are new to LLM systems and need to build fluency from scratch.

```
001_foundations.md
    ↓
002_evaluation_methods.md
    ↓
004_golden_datasets.md
    ↓
005_hallucination_and_groundedness.md
    ↓
006_prompt_testing.md
    ↓
017_test_framework_design.md
    ↓
016_cicd_and_quality_gates.md
```

**Time estimate:** 2–3 days of focused study + 1 week of hands-on practice.

### Path B — Building an Evaluation System (practitioner focus)

For engineers tasked with building or overhauling an evaluation pipeline.

```
002_evaluation_methods.md
    ↓
003_llm_as_judge.md
    ↓
004_golden_datasets.md
    ↓
020_statistical_methods.md
    ↓
017_test_framework_design.md
    ↓
018_synthetic_data_generation.md
    ↓
016_cicd_and_quality_gates.md
```

**Time estimate:** 3–4 days of study + 2 weeks of implementation.

### Path C — Agent and Safety Testing

For engineers working specifically on agentic or high-risk AI systems.

```
001_foundations.md
    ↓
010_tool_and_function_calling.md
    ↓
008_agent_and_orchestration.md
    ↓
009_multi_turn_and_dialog.md
    ↓
011_safety_guardrails_red_teaming.md
    ↓
012_bias_and_fairness.md
    ↓
014_drift_and_production_monitoring.md
```

**Time estimate:** 3–4 days of study + 2 weeks of hands-on testing.

### Path D — Production Monitoring and Reliability

For engineers responsible for ongoing quality after deployment.

```
002_evaluation_methods.md
    ↓
014_drift_and_production_monitoring.md
    ↓
015_observability.md
    ↓
013_performance_and_cost.md
    ↓
016_cicd_and_quality_gates.md
    ↓
020_statistical_methods.md
```

**Time estimate:** 2–3 days of study + 1 week of instrumentation setup.

---

## 7. Cross-Reference Matrix

This matrix shows which satellite files are directly relevant to each other. Use it to navigate from one topic to related topics without going back to the index.

| File | Directly related to |
|------|---------------------|
| 001 Foundations | 002, 011, 017 |
| 002 Evaluation Methods | 003, 004, 005, 006, 007, 016, 017, 020 |
| 003 LLM-as-Judge | 002, 004, 005, 006, 020 |
| 004 Golden Datasets | 002, 003, 005, 006, 007, 012, 014, 016, 018 |
| 005 Hallucination | 002, 003, 004, 007, 014, 015, 021 |
| 006 Prompt Testing | 002, 003, 004, 008, 011, 016 |
| 007 RAG Testing | 002, 005, 004, 015 |
| 008 Agent Testing | 009, 010, 011, 015 |
| 009 Multi-Turn | 008, 010, 011 |
| 010 Tool Calling | 008, 009, 016, 017 |
| 011 Safety & Red Teaming | 004, 006, 008, 009, 012, 016, 019, 021, 022 |
| 012 Bias & Fairness | 004, 011, 020, 021, 022 |
| 013 Performance & Cost | 015, 016 |
| 014 Drift & Monitoring | 002, 004, 015, 019, 020 |
| 015 Observability | 013, 014, 016 |
| 016 CI/CD & Quality Gates | 002, 004, 006, 013, 015, 017 |
| 017 Test Framework Design | 001, 002, 010, 016, 018 |
| 018 Synthetic Data | 004, 011, 017 |
| 019 ML Pipeline Testing | 004, 011, 014, 020 |
| 020 Statistical Methods | 002, 003, 012, 014, 019 |
| 021 Healthcare | 005, 011, 012 |
| 022 Finance | 005, 011, 012 |

---

*This document is the hub of the AI Testing Handbook knowledge system. All satellite files (`001_foundations.md` through `022_domain_finance.md`) expand individual topics with full theory, workflows, code snippets in Python, and tool guidance.*
