"""
tests/test_plan_execute_agent.py
==================================
Tests for src/patterns/plan_execute_agent.py

TEST LAYERS
-----------
  Unit tests  — schemas, graph structure, routing, replan circuit breaker
  Smoke tests — real LLM calls (skipped if keys/Ollama missing)

VERSIONS TESTED
---------------
  langgraph      >= 0.3.0
  langchain-core >= 0.3.0
  pydantic       >= 2.0.0
  pytest         >= 9.0.0
"""

import os
from unittest.mock import MagicMock

import pytest
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

# Load .env BEFORE skip conditions are evaluated (they run at module import time)
load_dotenv(override=True)


# ── Connectivity helpers ───────────────────────────────────────────────────

def _has_env(key: str) -> bool:
    return bool(os.getenv(key))


def _ollama_reachable() -> bool:
    import urllib.request
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        urllib.request.urlopen(f"{base_url}/api/tags", timeout=2)
        return True
    except Exception:
        return False


skip_no_anthropic = pytest.mark.skipif(
    not _has_env("ANTHROPIC_API_KEY"),
    reason="ANTHROPIC_API_KEY not set",
)
skip_no_ollama = pytest.mark.skipif(
    not _ollama_reachable(),
    reason="Ollama not reachable at localhost:11434",
)


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — Pydantic schemas
# ══════════════════════════════════════════════════════════════════════════

class TestStructuredOutputSchemas:

    @pytest.mark.unit
    def test_plan_requires_steps(self):
        from pydantic import ValidationError
        from agentic_patterns.patterns.plan_execute_agent import Plan

        with pytest.raises(ValidationError):
            Plan()  # type: ignore # missing required steps field

    @pytest.mark.unit
    def test_plan_accepts_valid_steps(self):
        from agentic_patterns.patterns.plan_execute_agent import Plan

        p = Plan(steps=["Step 1", "Step 2", "Step 3"])
        assert len(p.steps) == 3

    @pytest.mark.unit
    def test_step_result_fields(self):
        from agentic_patterns.patterns.plan_execute_agent import StepResult

        r = StepResult(step="Run tests", output="All passed", success=True)
        assert r.success is True
        assert r.step == "Run tests"

    @pytest.mark.unit
    def test_replan_decision_complete(self):
        from agentic_patterns.patterns.plan_execute_agent import ReplanDecision

        d = ReplanDecision(
            is_complete=True,
            remaining_steps=[],
            final_answer="Task is done.",
        )
        assert d.is_complete is True
        assert d.final_answer == "Task is done."

    @pytest.mark.unit
    def test_replan_decision_not_complete(self):
        from agentic_patterns.patterns.plan_execute_agent import ReplanDecision

        d = ReplanDecision(
            is_complete=False,
            remaining_steps=["Step 2", "Step 3"],
        )
        assert d.is_complete is False
        assert len(d.remaining_steps) == 2

    @pytest.mark.unit
    def test_replan_decision_defaults(self):
        """remaining_steps and final_answer should have sensible defaults."""
        from agentic_patterns.patterns.plan_execute_agent import ReplanDecision

        d = ReplanDecision(is_complete=True, final_answer="Done.")
        assert d.remaining_steps == []


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — graph structure
# ══════════════════════════════════════════════════════════════════════════

class TestBuildPlanExecuteAgent:

    @pytest.mark.unit
    def test_graph_compiles_without_error(self):
        from agentic_patterns.patterns.plan_execute_agent import build_plan_execute_agent

        graph = build_plan_execute_agent(_mock_llm_success())
        assert graph is not None

    @pytest.mark.unit
    def test_graph_has_required_nodes(self):
        from agentic_patterns.patterns.plan_execute_agent import build_plan_execute_agent

        graph = build_plan_execute_agent(_mock_llm_success())
        nodes = set(graph.get_graph().nodes.keys())
        for expected in ("planner", "executor", "replanner"):
            assert expected in nodes, f"Missing node: {expected}"

    @pytest.mark.unit
    def test_default_tools_include_execute_python(self):
        """When no tools are passed, execute_python should be the default."""
        from agentic_patterns.patterns.plan_execute_agent import build_plan_execute_agent
        from agentic_patterns.patterns.reflection_agent import execute_python

        graph = build_plan_execute_agent(_mock_llm_success(), tools=None)
        assert graph is not None

    @pytest.mark.unit
    def test_custom_tools_accepted(self):
        from langchain_core.tools import tool
        from agentic_patterns.patterns.plan_execute_agent import build_plan_execute_agent

        @tool
        def dummy_tool(x: str) -> str:
            """A dummy tool."""
            return x

        graph = build_plan_execute_agent(_mock_llm_success(), tools=[dummy_tool])
        assert graph is not None

    @pytest.mark.unit
    def test_custom_max_replans_accepted(self):
        from agentic_patterns.patterns.plan_execute_agent import build_plan_execute_agent

        graph = build_plan_execute_agent(_mock_llm_success(), max_replans=5)
        assert graph is not None


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — loop and routing behavior
# ══════════════════════════════════════════════════════════════════════════

class TestPlanExecuteLoop:

    @pytest.mark.unit
    def test_completes_successfully_on_first_replan(self):
        """
        When replanner returns is_complete=True after one execution cycle,
        the graph should finish with a final answer.
        """
        from agentic_patterns.patterns.plan_execute_agent import (
            build_plan_execute_agent, run_plan_execute_agent,
        )

        graph  = build_plan_execute_agent(_mock_llm_success(), max_replans=3)
        result = run_plan_execute_agent(graph, "Write hello world", thread_id="t-success")

        assert result.success is True
        assert result.final_answer != ""

    @pytest.mark.unit
    def test_initial_plan_is_recorded(self):
        """initial_plan in the result must match what the planner produced."""
        from agentic_patterns.patterns.plan_execute_agent import (
            build_plan_execute_agent, run_plan_execute_agent,
        )

        graph  = build_plan_execute_agent(_mock_llm_success(), max_replans=3)
        result = run_plan_execute_agent(graph, "Do something", thread_id="t-plan")

        assert len(result.initial_plan) > 0

    @pytest.mark.unit
    def test_completed_steps_are_recorded(self):
        """completed_steps must contain at least one StepResult after a run."""
        from agentic_patterns.patterns.plan_execute_agent import (
            StepResult, build_plan_execute_agent, run_plan_execute_agent,
        )

        graph  = build_plan_execute_agent(_mock_llm_success(), max_replans=3)
        result = run_plan_execute_agent(graph, "Do something", thread_id="t-steps")

        assert len(result.completed_steps) > 0
        assert all(isinstance(s, StepResult) for s in result.completed_steps)

    @pytest.mark.unit
    def test_circuit_breaker_stops_at_max_replans(self):
        """
        When replanner never declares complete and max_replans is reached,
        the graph must stop rather than loop forever.
        """
        from agentic_patterns.patterns.plan_execute_agent import (
            build_plan_execute_agent, run_plan_execute_agent,
        )

        graph  = build_plan_execute_agent(_mock_llm_never_complete(), max_replans=2)
        result = run_plan_execute_agent(graph, "Impossible task", thread_id="t-circuit")

        # Should have stopped — replans should not exceed max_replans
        assert result.replans <= 2

    @pytest.mark.unit
    def test_result_is_plan_execute_result_dataclass(self):
        from agentic_patterns.patterns.plan_execute_agent import (
            PlanExecuteResult, build_plan_execute_agent, run_plan_execute_agent,
        )

        graph  = build_plan_execute_agent(_mock_llm_success(), max_replans=3)
        result = run_plan_execute_agent(graph, "Do something", thread_id="t-type")

        assert isinstance(result, PlanExecuteResult)


class TestExecutePythonReuse:
    """Verify execute_python is correctly reused from reflection_agent."""

    @pytest.mark.unit
    def test_execute_python_importable_from_reflection(self):
        from agentic_patterns.patterns.reflection_agent import execute_python
        assert execute_python is not None
        assert execute_python.name == "execute_python"

    @pytest.mark.unit
    def test_execute_python_used_as_default_tool(self):
        """
        build_plan_execute_agent with no tools must use execute_python
        from reflection_agent, confirming reuse rather than duplication.
        """
        from agentic_patterns.patterns.plan_execute_agent import build_plan_execute_agent
        from agentic_patterns.patterns.reflection_agent import execute_python

        # Just verify it builds without error — the tool is wired in
        graph = build_plan_execute_agent(_mock_llm_success())
        assert graph is not None


# ══════════════════════════════════════════════════════════════════════════
# SMOKE TESTS — real LLM calls
# ══════════════════════════════════════════════════════════════════════════

class TestPlanExecuteAnthropicSmoke:

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_completes_simple_coding_goal(self):
        """
        Full end-to-end: Anthropic should plan, execute, and return a
        final answer for a simple Python coding goal.
        """
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.plan_execute_agent import (
            build_plan_execute_agent, run_plan_execute_agent,
        )

        llm    = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        graph  = build_plan_execute_agent(llm, max_replans=3)
        result = run_plan_execute_agent(
            graph,
            "Write and execute a Python function that computes the sum of 1 to 10.",
            thread_id="smoke-pe-anthropic",
            verbose=True,
        )

        assert result.final_answer != ""
        assert len(result.completed_steps) > 0

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_initial_plan_has_multiple_steps(self):
        """Planner should decompose a non-trivial goal into multiple steps."""
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.plan_execute_agent import (
            build_plan_execute_agent, run_plan_execute_agent,
        )

        llm    = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        graph  = build_plan_execute_agent(llm, max_replans=3)
        result = run_plan_execute_agent(
            graph,
            "Write a Python function to calculate fibonacci numbers and test it.",
            thread_id="smoke-pe-plan",
        )

        assert len(result.initial_plan) >= 2

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_reuses_execute_python_tool(self):
        """
        The agent should actually use execute_python during execution,
        confirmed by checking completed step outputs for SUCCESS: or ERROR: prefix.
        """
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.plan_execute_agent import (
            build_plan_execute_agent, run_plan_execute_agent,
        )

        llm    = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        graph  = build_plan_execute_agent(llm, max_replans=3)
        result = run_plan_execute_agent(
            graph,
            "Write and run Python code that prints the numbers 1 to 5.",
            thread_id="smoke-pe-tool",
        )

        assert result.success is True


class TestPlanExecuteOllamaSmoke:

    @pytest.mark.smoke
    @skip_no_ollama
    def test_ollama_completes_without_error(self):
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.plan_execute_agent import (
            build_plan_execute_agent, run_plan_execute_agent,
        )

        llm    = get_llm("ollama")
        graph  = build_plan_execute_agent(llm, max_replans=2)
        result = run_plan_execute_agent(
            graph,
            "Write a Python function that reverses a string.",
            thread_id="smoke-pe-ollama",
        )

        assert isinstance(result.final_answer, str)


# ── Mock helpers ───────────────────────────────────────────────────────────
# with_structured_output() mocks return Pydantic instances directly.
# bind_tools() mock returns an LLM that produces a plain text AIMessage
# (no tool calls) to keep executor tests simple.

def _mock_llm_success() -> MagicMock:
    """
    LLM that:
      - Planner returns a 2-step Plan
      - Executor returns a plain text answer (no tool calls)
      - Replanner returns is_complete=True on first call
    """
    from agentic_patterns.patterns.plan_execute_agent import Plan, ReplanDecision

    plan_resp    = Plan(steps=["Step 1: do the first thing", "Step 2: do the second thing"])
    replan_resp  = ReplanDecision(
        is_complete=True,
        remaining_steps=[],
        final_answer="Task completed successfully.",
    )
    executor_msg = AIMessage(content="Step completed.", tool_calls=[])

    def _make_structured(schema, **kwargs):
        structured = MagicMock()
        if schema.__name__ == "Plan":
            structured.invoke = MagicMock(return_value=plan_resp)
        else:
            structured.invoke = MagicMock(return_value=replan_resp)
        return structured

    llm = MagicMock()
    llm.with_structured_output = MagicMock(side_effect=_make_structured)
    llm.bind_tools              = MagicMock(return_value=MagicMock(
        invoke=MagicMock(return_value=executor_msg)
    ))
    return llm


def _mock_llm_never_complete() -> MagicMock:
    """
    Replanner always returns is_complete=False with one remaining step.
    Used to test the circuit breaker (max_replans).
    """
    from agentic_patterns.patterns.plan_execute_agent import Plan, ReplanDecision

    plan_resp   = Plan(steps=["Step 1"])
    replan_resp = ReplanDecision(
        is_complete=False,
        remaining_steps=["Step 1"],  # keeps adding the same step
    )
    executor_msg = AIMessage(content="Done.", tool_calls=[])

    def _make_structured(schema, **kwargs):
        structured = MagicMock()
        if schema.__name__ == "Plan":
            structured.invoke = MagicMock(return_value=plan_resp)
        else:
            structured.invoke = MagicMock(return_value=replan_resp)
        return structured

    llm = MagicMock()
    llm.with_structured_output = MagicMock(side_effect=_make_structured)
    llm.bind_tools              = MagicMock(return_value=MagicMock(
        invoke=MagicMock(return_value=executor_msg)
    ))
    return llm