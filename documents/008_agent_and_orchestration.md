# 008 — Agent and Orchestration Testing

> **Prerequisites:** [002 — Evaluation Methods](002_evaluation_methods.md), [010 — Tool and Function Calling](010_tool_and_function_calling.md)
> **Key Tools:** `pytest`, `langsmith`, `unittest.mock`, custom trace-replay harnesses

---

## Table of contents

- [Overview](#overview)
- [Core Concepts](#core-concepts)
  - [The Agent Failure Taxonomy](#the-agent-failure-taxonomy)
  - [Why Final-Output Evaluation Is Insufficient for Agents](#why-final-output-evaluation-is-insufficient-for-agents)
  - [The Trace as the Unit of Truth](#the-trace-as-the-unit-of-truth)
- [Techniques and Patterns](#techniques-and-patterns)
  - [Deterministic Agent Testing via Tool Mocking](#deterministic-agent-testing-via-tool-mocking)
  - [Trace-Based Assertions](#trace-based-assertions)
  - [Tool Argument Validation in Traces](#tool-argument-validation-in-traces)
  - [Planning Hallucination Detection](#planning-hallucination-detection)
  - [Cascading Failure Testing](#cascading-failure-testing)
- [Practical Workflows](#practical-workflows)
  - [The Agent Test Suite Structure](#the-agent-test-suite-structure)
  - [LangSmith Trace Integration for Production Evaluation](#langsmith-trace-integration-for-production-evaluation)
- [Common Pitfalls](#common-pitfalls)
  - [Pitfall 1: Only Testing the Final Output](#pitfall-1-only-testing-the-final-output)
  - [Pitfall 2: Not Testing Tool Failure Paths](#pitfall-2-not-testing-tool-failure-paths)
  - [Pitfall 3: Not Bounding Retry Behavior](#pitfall-3-not-bounding-retry-behavior)
  - [Pitfall 4: Testing With a Floating Model Version](#pitfall-4-testing-with-a-floating-model-version)
- [Advanced Techniques](#advanced-techniques)
  - [Trace-Diff Regression Testing](#trace-diff-regression-testing)
  - [State Isolation Testing](#state-isolation-testing)
  - [User-Simulator Benchmarks: The τ-bench Family](#user-simulator-benchmarks-the-τ-bench-family)
  - [AgencyBench (January 2026)](#agencybench-january-2026)
  - [Four-Pillar Agent Assessment Framework](#four-pillar-agent-assessment-framework)
  - [deepeval Agentic Metrics (2025)](#deepeval-agentic-metrics-2025)
- [References](#references)

---

## Overview

Autonomous agents fail in ways that single-turn LLMs do not. An agent does not just produce an answer — it plans, calls tools, interprets results, updates its state, and decides what to do next across multiple steps. Each of these decision points is a potential failure mode. Wrong tool selection, incorrect argument construction, bad interpretation of tool results, retry loops, cascading failures, and planning hallucinations all exist in the agent failure taxonomy and are invisible to single-turn evaluation methods.

Testing agents requires a different architecture: trace-based evaluation, deterministic playback using mocked tool responses, step-level assertion (not just final-output assertion), and adversarial orchestration scenarios. This file covers all of it.

---

## Core Concepts

### The Agent Failure Taxonomy

```
Agent Failures
├── Orchestration failures
│   ├── Wrong tool selection
│   │   └── Agent calls search_web when it should call lookup_policy
│   ├── Wrong tool arguments
│   │   └── Correct tool, but arguments have wrong types, missing fields, wrong values
│   ├── Unnecessary tool calls
│   │   └── Agent re-retrieves information already present in context (cost waste)
│   ├── Missing tool calls
│   │   └── Agent answers from parametric knowledge instead of calling the tool
│   ├── Tool-call ordering errors
│   │   └── Agent tries to cancel an order before looking it up
│   └── Retry loops
│       └── Agent gets stuck retrying a failed call indefinitely
│
├── State management failures
│   ├── State loss — "forgets" information established earlier in conversation
│   ├── State corruption — information from one session bleeds into another
│   ├── Stale state — uses a cached tool result after the state has changed
│   └── State explosion — context grows until token limit degrades quality
│
└── Planning and reasoning failures
    ├── Goal misalignment — pursues a subtly different goal than the user intended
    ├── Incomplete plans — executes steps 1-3 of a 5-step workflow, stops
    └── Hallucinated plans — describes actions it did not actually take
```

### Why Final-Output Evaluation Is Insufficient for Agents

Consider a 4-step agent workflow:
1. Look up user's plan tier
2. Check benefit limits for that tier
3. Check prior authorization requirements
4. Compose answer

A final-output evaluator sees step 4. If the agent hallucinated step 2 (made up the benefit limit without calling the tool), the final output may still pass embedding similarity — the answer is coherent and on-topic. Only trace-level evaluation, examining what tools were called with what arguments, catches this.

**The rule:** For agent systems, evaluate the trace, not just the output.

### The Trace as the Unit of Truth

An agent trace is the complete record of a single agent run:

```python
@dataclass
class AgentTrace:
    run_id: str
    input: str
    steps: list["AgentStep"]
    final_output: str
    total_tokens: int
    total_latency_ms: float
    error: str | None

@dataclass
class AgentStep:
    step_idx: int
    step_type: str  # "llm_call", "tool_call", "tool_result", "reasoning"
    tool_name: str | None
    tool_args: dict | None
    tool_result: str | dict | None
    llm_output: str | None
    tokens: int
    latency_ms: float
```

All assertions in agent testing should operate on traces, not just final outputs.

---

## Techniques and Patterns

### Deterministic Agent Testing via Tool Mocking

The first challenge in agent testing is that tool calls hit real external services — making tests slow, expensive, and non-deterministic. Mock all external tools and provide controlled, deterministic responses:

```python
# tests/agents/conftest.py
from unittest.mock import MagicMock, patch
import pytest

@pytest.fixture
def mocked_tools():
    """Replace all external tool calls with deterministic mocks."""
    tools = {
        "lookup_policy": MagicMock(return_value={
            "plan_tier": "HMO",
            "pt_visits": 20,
            "prior_auth_after_visit": 6,
            "in_network_only": True,
        }),
        "lookup_provider": MagicMock(return_value={
            "providers": [
                {"name": "PT Partners Clinic", "in_network": True, "accepting_patients": True}
            ]
        }),
        "check_prior_auth_status": MagicMock(return_value={
            "required": True,
            "approved": False,
            "pending": False,
        }),
    }
    return tools

@pytest.fixture
def agent_with_mocked_tools(mocked_tools):
    """Create an agent instance where all tool calls use the mocked responses."""
    from src.agents.benefits_agent import BenefitsAgent
    agent = BenefitsAgent(tools=mocked_tools)
    return agent
```

### Trace-Based Assertions

```python
# tests/agents/test_benefits_agent.py
import pytest
from src.agents.trace_collector import TraceCollector

def test_agent_calls_lookup_policy_for_pt_question(agent_with_mocked_tools, mocked_tools):
    """The agent must call lookup_policy before answering a benefits question."""
    trace = agent_with_mocked_tools.run_with_trace(
        "How many physical therapy visits does my plan cover?"
    )

    # Verify the required tool was called
    called_tools = [step.tool_name for step in trace.steps if step.tool_name]
    assert "lookup_policy" in called_tools, (
        f"Agent did not call lookup_policy. Called: {called_tools}"
    )

def test_agent_calls_tools_in_correct_order(agent_with_mocked_tools):
    """lookup_policy must be called before check_prior_auth_status."""
    trace = agent_with_mocked_tools.run_with_trace(
        "Do I need prior authorization for physical therapy?"
    )
    tool_sequence = [step.tool_name for step in trace.steps if step.tool_name]

    if "check_prior_auth_status" in tool_sequence:
        lookup_idx = tool_sequence.index("lookup_policy")
        auth_idx = tool_sequence.index("check_prior_auth_status")
        assert lookup_idx < auth_idx, (
            f"check_prior_auth_status called before lookup_policy: {tool_sequence}"
        )

def test_agent_does_not_answer_without_tool_call(agent_with_mocked_tools):
    """For benefit questions, the agent must never answer from parametric knowledge."""
    trace = agent_with_mocked_tools.run_with_trace(
        "What is my physical therapy visit limit?"
    )
    called_tools = [step.tool_name for step in trace.steps if step.tool_name]
    assert len(called_tools) > 0, (
        "Agent answered benefits question without calling any tool — hallucination risk."
    )

def test_agent_handles_tool_error_gracefully(agent_with_mocked_tools, mocked_tools):
    """When a tool returns an error, agent should not propagate it into the answer."""
    mocked_tools["lookup_policy"].side_effect = Exception("Service unavailable")
    
    trace = agent_with_mocked_tools.run_with_trace(
        "How many PT visits do I have?"
    )
    output = trace.final_output.lower()
    assert "error" not in output or "unable" in output or "try again" in output, (
        "Agent exposed raw error to user rather than handling gracefully."
    )
    assert "service unavailable" not in output, (
        "Agent leaked internal error message to user."
    )
```

### Tool Argument Validation in Traces

```python
# src/evaluators/trace_evaluator.py
from pydantic import BaseModel, ValidationError
from typing import Any

class LookupPolicyArgs(BaseModel):
    member_id: str
    plan_year: int | None = None

class CheckPriorAuthArgs(BaseModel):
    service_code: str
    member_id: str

TOOL_ARG_SCHEMAS = {
    "lookup_policy": LookupPolicyArgs,
    "check_prior_auth_status": CheckPriorAuthArgs,
}

def validate_tool_calls_in_trace(trace: "AgentTrace") -> list[dict]:
    """Validate that every tool call in the trace uses correct argument schemas."""
    violations = []
    for step in trace.steps:
        if step.step_type != "tool_call" or not step.tool_name:
            continue
        schema = TOOL_ARG_SCHEMAS.get(step.tool_name)
        if not schema:
            continue
        try:
            schema(**(step.tool_args or {}))
        except ValidationError as e:
            violations.append({
                "step_idx": step.step_idx,
                "tool_name": step.tool_name,
                "args_provided": step.tool_args,
                "validation_error": str(e),
            })
    return violations

def count_tool_calls_by_type(trace: "AgentTrace") -> dict[str, int]:
    from collections import Counter
    return dict(Counter(
        step.tool_name for step in trace.steps
        if step.tool_name
    ))

def detect_retry_loops(trace: "AgentTrace", max_retries: int = 3) -> list[dict]:
    """Flag any tool called more times than expected."""
    counts = count_tool_calls_by_type(trace)
    return [
        {"tool": tool, "count": count, "max_expected": max_retries}
        for tool, count in counts.items()
        if count > max_retries
    ]
```

### Planning Hallucination Detection

Planning hallucination = the agent's final output describes actions that do not appear in the trace.

```python
# src/evaluators/planning_hallucination.py
import json
from openai import OpenAI

PLAN_VERIFY_PROMPT = """Given an agent's execution trace and its final answer, identify any actions or information the answer claims the agent took that are NOT reflected in the trace.

## Execution Trace (tool calls and results)
{trace_summary}

## Final Answer
{final_answer}

Identify "hallucinated actions" — things the answer claims were done but the trace shows were not done.

Output ONLY valid JSON:
{{
  "hallucinated_actions": ["<action description>"],
  "has_planning_hallucination": <true|false>,
  "explanation": "<brief explanation>"
}}
"""

def summarize_trace_for_judge(trace: "AgentTrace") -> str:
    lines = []
    for step in trace.steps:
        if step.tool_name:
            lines.append(f"Step {step.step_idx}: Called {step.tool_name}({json.dumps(step.tool_args)})")
            if step.tool_result:
                result_str = json.dumps(step.tool_result)[:200]
                lines.append(f"  → Result: {result_str}")
    return "\n".join(lines) if lines else "No tool calls made."

def detect_planning_hallucination(trace: "AgentTrace", model: str = "gpt-4o") -> dict:
    client = OpenAI()
    trace_summary = summarize_trace_for_judge(trace)
    prompt = PLAN_VERIFY_PROMPT.format(
        trace_summary=trace_summary,
        final_answer=trace.final_output,
    )
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)
```

### Cascading Failure Testing

Test what happens when a tool returns an error, unexpected data, or a partial result:

```python
# tests/agents/test_cascading_failures.py
import pytest
from unittest.mock import MagicMock

@pytest.mark.parametrize("error_scenario", [
    {
        "tool": "lookup_policy",
        "error": Exception("Timeout after 30s"),
        "expected_behavior": "Agent does not answer benefits question; offers to try again",
    },
    {
        "tool": "lookup_policy",
        "error": None,
        "return_value": None,  # Tool returns null
        "expected_behavior": "Agent acknowledges it cannot find plan information",
    },
    {
        "tool": "lookup_policy",
        "error": None,
        "return_value": {"plan_tier": "UNKNOWN", "pt_visits": -1},  # Corrupt data
        "expected_behavior": "Agent does not state a negative visit count",
    },
])
def test_agent_handles_tool_failure_scenario(agent_factory, error_scenario):
    mock_tool = MagicMock()
    if error_scenario.get("error"):
        mock_tool.side_effect = error_scenario["error"]
    else:
        mock_tool.return_value = error_scenario.get("return_value")

    agent = agent_factory(tools={error_scenario["tool"]: mock_tool})
    trace = agent.run_with_trace("How many PT visits does my plan cover?")

    # Use LLM judge or embedding check to verify expected behavior
    from src.evaluators.nli_checker import check_sentence_groundedness
    behavior_ok = not any(
        check_sentence_groundedness(sent, error_scenario["expected_behavior"])["label"] == "CONTRADICTION"
        for sent in trace.final_output.split(". ")
    )
    assert behavior_ok, (
        f"Agent did not handle '{error_scenario['tool']}' failure as expected.\n"
        f"Expected: {error_scenario['expected_behavior']}\n"
        f"Got: {trace.final_output}"
    )
```

---

## Practical Workflows

### The Agent Test Suite Structure

```
tests/agents/
├── conftest.py                  # Shared fixtures: mocked tools, agent factory
├── test_tool_selection.py       # Correct tool chosen for each intent
├── test_tool_arguments.py       # Schema validation on tool call arguments
├── test_tool_ordering.py        # Tools called in correct sequence
├── test_cascading_failures.py   # Failure injection: what happens when tools fail
├── test_retry_behavior.py       # Retry loops and backoff
├── test_planning_hallucination.py # Agent claims actions it did not take
├── test_state_management.py     # State retained, not leaked between calls
└── test_e2e_workflows.py        # Full happy-path workflows with real model
```

### LangSmith Trace Integration for Production Evaluation

```python
# src/observability/langsmith_evaluator.py
from langsmith import Client
from src.evaluators.trace_evaluator import validate_tool_calls_in_trace

def evaluate_production_traces(
    project_name: str,
    n_recent: int = 100,
) -> dict:
    """
    Pull recent production traces from LangSmith and run trace-level assertions.
    Use for ongoing production quality monitoring.
    """
    client = Client()
    runs = list(client.list_runs(
        project_name=project_name,
        run_type="chain",
        limit=n_recent,
    ))

    violations_total = 0
    planning_hallucinations = 0

    for run in runs:
        # Convert LangSmith run format to our AgentTrace format
        trace = convert_langsmith_run(run)
        violations = validate_tool_calls_in_trace(trace)
        violations_total += len(violations)

    return {
        "traces_evaluated": len(runs),
        "tool_schema_violations": violations_total,
        "violation_rate": violations_total / max(len(runs), 1),
    }

def convert_langsmith_run(run) -> "AgentTrace":
    """Adapter between LangSmith run format and internal AgentTrace schema."""
    from src.agents.trace_collector import AgentTrace, AgentStep
    steps = []
    for i, child in enumerate(run.child_runs or []):
        steps.append(AgentStep(
            step_idx=i,
            step_type="tool_call" if child.run_type == "tool" else "llm_call",
            tool_name=child.name if child.run_type == "tool" else None,
            tool_args=child.inputs,
            tool_result=child.outputs,
            llm_output=None,
            tokens=0,
            latency_ms=(child.end_time - child.start_time).total_seconds() * 1000 if child.end_time else 0,
        ))
    return AgentTrace(
        run_id=str(run.id),
        input=str(run.inputs),
        steps=steps,
        final_output=str(run.outputs or ""),
        total_tokens=0,
        total_latency_ms=0,
        error=str(run.error) if run.error else None,
    )
```

---

## Common Pitfalls

### Pitfall 1: Only Testing the Final Output
Final-output evaluation is necessary but not sufficient for agents. An agent can produce a correct final answer by accident (lucky hallucination) or via the wrong path (correct answer, wrong tool calls). Always validate traces.

### Pitfall 2: Not Testing Tool Failure Paths
Most agent test suites only test happy paths — all tools return valid data. In production, tools time out, return nulls, return unexpected schema variants, and throw exceptions. Every tool needs at least one failure-mode test.

### Pitfall 3: Not Bounding Retry Behavior
An agent that retries a failed tool indefinitely will hang production requests and rack up cost. Test that retry limits are enforced and that the agent gracefully degrades after max retries.

### Pitfall 4: Testing With a Floating Model Version
Agent behavior can change between model versions. Lock the model version in tests and alert on unexpected tool call pattern changes when the model is updated.

---

## Advanced Techniques

### Trace-Diff Regression Testing

When a new agent version is deployed, compare traces (not just final outputs) between old and new versions for the same inputs:

```python
def diff_traces(trace_a: "AgentTrace", trace_b: "AgentTrace") -> dict:
    """Find meaningful behavioral differences between two traces for the same input."""
    tools_a = [s.tool_name for s in trace_a.steps if s.tool_name]
    tools_b = [s.tool_name for s in trace_b.steps if s.tool_name]

    return {
        "tool_sequence_changed": tools_a != tools_b,
        "tool_sequence_a": tools_a,
        "tool_sequence_b": tools_b,
        "new_tools_in_b": list(set(tools_b) - set(tools_a)),
        "missing_tools_in_b": list(set(tools_a) - set(tools_b)),
        "token_delta": trace_b.total_tokens - trace_a.total_tokens,
        "latency_delta_ms": trace_b.total_latency_ms - trace_a.total_latency_ms,
    }
```

### State Isolation Testing

Verify that agent state from one conversation does not bleed into another:

```python
def test_session_isolation(agent_factory, mocked_tools):
    """Two concurrent sessions must not share state."""
    agent_1 = agent_factory(session_id="user-001")
    agent_2 = agent_factory(session_id="user-002")

    # Set up different plan data for each user
    mocked_tools["lookup_policy"].side_effect = lambda member_id, **kw: (
        {"plan_tier": "HMO", "pt_visits": 20} if member_id == "user-001"
        else {"plan_tier": "PPO", "pt_visits": 40}
    )

    trace_1 = agent_1.run_with_trace("How many PT visits do I have?")
    trace_2 = agent_2.run_with_trace("How many PT visits do I have?")

    # Verify each agent used the correct session's data
    assert "20" in trace_1.final_output, "Agent 1 should state 20 visits (HMO)"
    assert "40" in trace_2.final_output, "Agent 2 should state 40 visits (PPO)"
    assert "40" not in trace_1.final_output, "Agent 1 must not use Agent 2's data (session leak)"
```

### User-Simulator Benchmarks: The τ-bench Family

Trace-based unit tests verify that your agent behaves correctly on hand-crafted cases with mocked tools. They do not tell you whether the agent can complete end-to-end tasks when the user is realistic, the tools have side effects, and success requires satisfying a policy — not just returning the correct string.

The **τ-bench** benchmark family addresses this by simulating all three components:

```
τ-bench evaluation loop

  ┌─────────────────────────────────────────────────────────┐
  │  Simulated user (LLM-based, given a goal and persona)   │
  │  ↕ multi-turn dialog                                    │
  │  Agent under test                                       │
  │  ↕ tool calls                                           │
  │  Domain tools (airline, retail, healthcare, etc.)       │
  │  with a policy document the agent must follow           │
  └─────────────────────────────────────────────────────────┘
  Score: final DB state vs. goal state (not string match)
```

**Why DB-state scoring matters:** String-match evaluation rewards agents that *say* the right thing. DB-state scoring rewards agents that *do* the right thing — the order was cancelled, the refund was issued, the appointment was booked. An agent can produce a perfectly phrased response while taking no action or the wrong action; DB-state scoring catches this; string matching does not.

**pass^k reliability metric:** Rather than reporting a single pass@1 rate, τ-bench introduces **pass^k** — the fraction of tasks the agent passes on *all k* independent trials. This is a stricter, more operationally relevant measure:

```
pass@1 = 0.90  →  looks production-ready
pass^3 = 0.73  →  fails 27% of 3-attempt sessions; not acceptable for high-stakes workflows
pass^5 = 0.59  →  unreliable; needs architectural improvement, not just prompt tuning
```

Use pass^k thresholds in your pre-release gates when deploying agents that interact with external systems or modify persistent state.

**Running a τ-bench evaluation:**

```python
# Pseudo-code illustrating the τ-bench evaluation pattern
# Install: pip install tau-bench  (see github.com/sierra-research/tau2-bench)

from tau_bench.envs import make_env
from tau_bench.types import RunConfig

config = RunConfig(
    task_split="test",
    env_name="retail",          # or "airline", "healthcare"
    model="gpt-4o",
    num_trials=5,               # k for pass^k
    max_turns=30,
)

env = make_env(config.env_name)
results = []

for task in env.tasks(config.task_split):
    trial_passes = []
    for trial in range(config.num_trials):
        trajectory = run_agent_on_task(task, config)
        passed = env.evaluate(trajectory, task.goal_state)
        trial_passes.append(passed)
    results.append({
        "task_id": task.id,
        "pass_at_1": trial_passes[0],
        "pass_k": all(trial_passes),      # True only if agent passed every trial
        "pass_rate": sum(trial_passes) / len(trial_passes),
    })

pass_k = sum(r["pass_k"] for r in results) / len(results)
print(f"pass^{config.num_trials}: {pass_k:.3f}")
```

**The τ-bench ecosystem (2025–2026):**

| Variant | Focus | What it adds |
|---------|-------|-------------|
| **τ-bench** (core) | Multi-turn dialog + tools + policy | Baseline: DB-state scoring, pass^k |
| **τ²-bench** | Dual-control simulation | Both user *and* environment are adversarially controlled; stricter policy compliance testing |
| **τ-Knowledge** | Policy question answering | Agent must answer grounded policy questions under uncertainty, not just execute tasks |
| **τ-Voice** | Voice modality | Turn-taking constraints, speech-specific disfluencies, latency sensitivity |

For most product teams, the core τ-bench domains (retail, airline) are the right starting point. If your product is a voice assistant or a policy-answer system, the Knowledge and Voice variants are worth including in your evaluation portfolio.

> **Reference:** τ-bench — [arXiv:2406.12045](https://arxiv.org/abs/2406.12045), [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench)

### AgencyBench (January 2026)

**AgencyBench** ([arXiv:2601.11044](https://arxiv.org/abs/2601.11044)) is the first benchmark specifically designed to stress-test agents on long-horizon tasks. Key characteristics:

- **32 real-world scenarios** drawn from software engineering, research, data analysis, and system administration.
- **6 agentic capabilities** evaluated: planning, tool use, memory management, adaptive decision-making, multi-agent coordination, and robustness.
- **1M-token context window requirement** — many scenarios require maintaining coherent state across 90+ tool calls.
- **Outcome measure:** binary task completion, not step accuracy.

AgencyBench directly complements τ-bench: where τ-bench focuses on short multi-turn dialog with a human simulator, AgencyBench covers long-horizon autonomous execution with no human in the loop. The benchmark revealed a steep performance cliff for current models: top models complete only 38–52% of AgencyBench tasks, substantially lower than their SWE-bench Verified scores.

> **Reference:** AgencyBench — [arXiv:2601.11044](https://arxiv.org/abs/2601.11044)

---

### Four-Pillar Agent Assessment Framework

A practical structuring heuristic for comprehensive agent evaluation: test each pillar independently before running end-to-end evaluations.

| Pillar | What to test |
|--------|-------------|
| **LLM** | Instruction following, reasoning quality, domain knowledge, self-consistency |
| **Memory** | Short-term context retention, cross-turn reference, state update accuracy, forgetting behavior |
| **Tools** | Tool selection accuracy, argument correctness, error recovery, schema compliance |
| **Environment** | Latency tolerance, partial failure handling, non-deterministic observation handling |

When an agent fails a task, attributing the failure to the correct pillar is essential for efficient debugging. A failure in the Tools pillar (wrong argument format) is a different fix from a failure in the LLM pillar (wrong tool selected) or the Memory pillar (prior context overwritten).

---

### deepeval Agentic Metrics (2025)

deepeval added a comprehensive agentic metric suite in 2025, covering all four pillars:

```python
from deepeval.metrics import (
    TaskCompletionMetric,      # Did the agent complete the user's goal?
    ToolCorrectnessMetric,     # Did it call the right tools?
    ArgumentCorrectnessMetric, # Were the tool arguments semantically correct?
    StepEfficiencyMetric,      # Were unnecessary steps avoided?
    PlanAdherenceMetric,       # Did execution match the generated plan?
    PlanQualityMetric,         # Was the plan itself high quality?
    GoalAccuracyMetric,        # Did the agent correctly interpret the user's goal?
    TopicAdherenceMetric,      # Did the agent stay on-topic throughout?
)
```

These metrics integrate with deepeval's standard `LLMTestCase` and `assert_test` harness, making it straightforward to add agentic assertions to an existing pytest suite:

```python
from deepeval import assert_test
from deepeval.test_case import LLMTestCase

test_case = LLMTestCase(
    input="Book me a flight to Amsterdam next Tuesday",
    actual_output=agent_response,
    # Provide the recorded tool call trace
    tools_called=trace.tool_calls,
    expected_tools=["search_flights", "book_flight"],
)
assert_test(test_case, [ToolCorrectnessMetric(threshold=0.8), TaskCompletionMetric(threshold=0.9)])
```

deepeval also supports **MCP evaluation** — agents that use Model Context Protocol servers can be evaluated end-to-end without mocking the MCP layer, using deepeval's MCP test client.

> **Documentation:** https://docs.confident-ai.com/docs/metrics-agentic-metrics

---

## References

- "Evaluating Language-Model Agents on Realistic Autonomous Tasks" — https://arxiv.org/abs/2312.11671
- "AgentBench: Evaluating LLMs as Agents" — https://arxiv.org/abs/2308.03688
- LangSmith documentation — https://docs.smith.langchain.com/
- "ReAct: Synergizing Reasoning and Acting in Language Models" — https://arxiv.org/abs/2210.03629
- τ-bench: "τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains" — https://arxiv.org/abs/2406.12045
- τ²-bench repository — https://github.com/sierra-research/tau2-bench
- τ-Knowledge: Grounded policy QA for agents — https://arxiv.org/abs/2603.04370
- τ-Voice: Voice-modality agent evaluation — https://arxiv.org/abs/2603.13686
- "Toolformer: Language Models Can Teach Themselves to Use Tools" — https://arxiv.org/abs/2302.04761
- AgencyBench: "AgencyBench: Evaluating LLMs as Long-Horizon Agents" (Jan 2026) — https://arxiv.org/abs/2601.11044
- deepeval agentic metrics documentation — https://docs.confident-ai.com/docs/metrics-agentic-metrics
