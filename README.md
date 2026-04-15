# AI / LLM Testing Handbook

A living knowledge system for testing AI and LLM-based systems — written for software engineers who already know how to test software and need to build fluency in how testing changes when the system under test is probabilistic, generative, and continuously evolving.

## Start here

[AI_TESTING_HANDBOOK.md](AI_TESTING_HANDBOOK.md) is the hub. It contains the full philosophy, a master topic index with summaries of all 22 topics, a glossary, learning paths, and a cross-reference matrix.

## Repository structure

```
AI_TESTING_HANDBOOK.md   ← hub document (start here)
documents/               ← 22 topic deep-dives
  001_foundations.md
  002_evaluation_methods.md
  003_llm_as_judge.md
  ...
  022_domain_finance.md
```

## Topic groups

| Group | Files | Topics |
|-------|-------|--------|
| Foundations | 001–002 | Mental model shift, evaluation methods |
| Evaluation Deep-Dives | 003–004 | LLM-as-judge, golden datasets |
| Quality Practices | 005–007 | Hallucination, prompt testing, RAG |
| Agent and Interaction Testing | 008–010 | Agents, multi-turn dialog, tool calling |
| Safety and Fairness | 011–012 | Red teaming, bias testing |
| Operations and Performance | 013–016 | Latency/cost, drift, observability, CI/CD |
| Implementation | 017–020 | Framework design, synthetic data, ML pipelines, statistics |
| Domain Modules | 021–022 | Healthcare, Finance/Insurance |

## Learning paths

See the [Learning Paths section](AI_TESTING_HANDBOOK.md#6-learning-paths) in the hub for four role-based reading sequences (new to AI testing, building an eval system, agent/safety focus, production monitoring).
