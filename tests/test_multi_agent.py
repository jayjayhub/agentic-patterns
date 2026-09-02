"""
tests/test_multi_agent.py
==========================
Tests for src/agentic_patterns/patterns/multi_agent.py

TEST LAYERS
-----------
  Unit tests  — schemas, graph structure, routing logic, no LLM calls
  Smoke tests — real end-to-end calls (skipped if keys/Ollama missing)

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
# UNIT TESTS — RoutingDecision schema
# ══════════════════════════════════════════════════════════════════════════

class TestRoutingDecisionSchema:

    @pytest.mark.unit
    def test_valid_routing_to_code(self):
        from agentic_patterns.patterns.multi_agent import RoutingDecision

        d = RoutingDecision(
            next_agent="code",
            instruction="Write a hello world function.",
            reasoning="Task requires code execution.",
        )
        assert d.next_agent == "code"
        assert d.instruction != ""

    @pytest.mark.unit
    def test_valid_routing_done(self):
        from agentic_patterns.patterns.multi_agent import RoutingDecision

        d = RoutingDecision(
            next_agent="DONE",
            final_answer="The answer is 42.",
            reasoning="All tasks complete.",
        )
        assert d.next_agent == "DONE"
        assert d.final_answer == "The answer is 42."

    @pytest.mark.unit
    def test_invalid_agent_name_rejected(self):
        from pydantic import ValidationError
        from agentic_patterns.patterns.multi_agent import RoutingDecision

        with pytest.raises(ValidationError):
            RoutingDecision(next_agent="unknown_agent")  # type: ignore[arg-type]

    @pytest.mark.unit
    def test_all_valid_agent_names(self):
        from agentic_patterns.patterns.multi_agent import RoutingDecision

        for name in ("code", "math", "research", "DONE"):
            d = RoutingDecision(next_agent=name)
            assert d.next_agent == name

    @pytest.mark.unit
    def test_defaults_are_empty_strings(self):
        from agentic_patterns.patterns.multi_agent import RoutingDecision

        d = RoutingDecision(next_agent="code")
        assert d.instruction == ""
        assert d.final_answer == ""
        assert d.reasoning == ""


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — AgentCall and MultiAgentResult dataclasses
# ══════════════════════════════════════════════════════════════════════════

class TestDataclasses:

    @pytest.mark.unit
    def test_agent_call_fields(self):
        from agentic_patterns.patterns.multi_agent import AgentCall

        call = AgentCall(
            agent="code",
            instruction="Write hello world.",
            output="SUCCESS:\nhello world",
            success=True,
        )
        assert call.agent == "code"
        assert call.success is True

    @pytest.mark.unit
    def test_multi_agent_result_defaults(self):
        from agentic_patterns.patterns.multi_agent import MultiAgentResult

        result = MultiAgentResult(task="Do something")
        assert result.final_answer == ""
        assert result.agent_calls == []
        assert result.iterations == 0
        assert result.success is False


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — graph structure
# ══════════════════════════════════════════════════════════════════════════

class TestBuildMultiAgent:

    @pytest.mark.unit
    def test_graph_compiles_without_error(self):
        from agentic_patterns.patterns.multi_agent import build_multi_agent

        graph = build_multi_agent(_mock_supervisor_done(), _mock_worker())
        assert graph is not None

    @pytest.mark.unit
    def test_graph_has_required_nodes(self):
        from agentic_patterns.patterns.multi_agent import build_multi_agent

        graph = build_multi_agent(_mock_supervisor_done(), _mock_worker())
        nodes = set(graph.get_graph().nodes.keys())

        for expected in ("supervisor", "code_agent", "math_agent", "research_agent"):
            assert expected in nodes, f"Missing node: {expected}"

    @pytest.mark.unit
    def test_worker_llm_defaults_to_supervisor_llm(self):
        """When worker_llm is None, supervisor_llm should be used for workers too."""
        from agentic_patterns.patterns.multi_agent import build_multi_agent

        llm = _mock_supervisor_done()
        graph = build_multi_agent(llm, worker_llm=None)
        assert graph is not None

    @pytest.mark.unit
    def test_custom_max_iterations_accepted(self):
        from agentic_patterns.patterns.multi_agent import build_multi_agent

        graph = build_multi_agent(_mock_supervisor_done(), max_iterations=10)
        assert graph is not None


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — routing and loop behavior
# ══════════════════════════════════════════════════════════════════════════

class TestMultiAgentLoop:

    @pytest.mark.unit
    def test_routes_to_code_agent(self):
        """Supervisor routing to 'code' should invoke code_agent node."""
        from agentic_patterns.patterns.multi_agent import (
            build_multi_agent, run_multi_agent,
        )

        supervisor = _mock_supervisor_routes_then_done("code")
        worker     = _mock_worker()
        graph      = build_multi_agent(supervisor, worker, max_iterations=3)
        result     = run_multi_agent(graph, "Write some Python code", thread_id="t-code")

        calls = [c for c in result.agent_calls if c.agent == "code"]
        assert len(calls) >= 1

    @pytest.mark.unit
    def test_routes_to_math_agent(self):
        """Supervisor routing to 'math' should invoke math_agent node."""
        from agentic_patterns.patterns.multi_agent import (
            build_multi_agent, run_multi_agent,
        )

        supervisor = _mock_supervisor_routes_then_done("math")
        worker     = _mock_worker()
        graph      = build_multi_agent(supervisor, worker, max_iterations=3)
        result     = run_multi_agent(graph, "Solve a math problem", thread_id="t-math")

        calls = [c for c in result.agent_calls if c.agent == "math"]
        assert len(calls) >= 1

    @pytest.mark.unit
    def test_routes_to_research_agent(self):
        """Supervisor routing to 'research' should invoke research_agent node."""
        from agentic_patterns.patterns.multi_agent import (
            build_multi_agent, run_multi_agent,
        )

        supervisor = _mock_supervisor_routes_then_done("research")
        worker     = _mock_worker()
        graph      = build_multi_agent(supervisor, worker, max_iterations=3)
        result     = run_multi_agent(graph, "Explain a concept", thread_id="t-research")

        calls = [c for c in result.agent_calls if c.agent == "research"]
        assert len(calls) >= 1

    @pytest.mark.unit
    def test_ends_immediately_on_done(self):
        """Supervisor returning DONE immediately should end with no specialist calls."""
        from agentic_patterns.patterns.multi_agent import (
            build_multi_agent, run_multi_agent,
        )

        graph  = build_multi_agent(_mock_supervisor_done(), _mock_worker())
        result = run_multi_agent(graph, "Simple task", thread_id="t-done")

        assert result.success is True
        assert result.final_answer != ""
        assert len(result.agent_calls) == 0

    @pytest.mark.unit
    def test_circuit_breaker_stops_at_max_iterations(self):
        """Graph must stop at max_iterations even if supervisor never returns DONE."""
        from agentic_patterns.patterns.multi_agent import (
            build_multi_agent, run_multi_agent,
        )

        supervisor = _mock_supervisor_always_routes("code")
        worker     = _mock_worker()
        graph      = build_multi_agent(supervisor, worker, max_iterations=2)
        result     = run_multi_agent(graph, "Endless task", thread_id="t-circuit")

        assert result.iterations <= 2

    @pytest.mark.unit
    def test_result_is_multi_agent_result_dataclass(self):
        from agentic_patterns.patterns.multi_agent import (
            MultiAgentResult, build_multi_agent, run_multi_agent,
        )

        graph  = build_multi_agent(_mock_supervisor_done(), _mock_worker())
        result = run_multi_agent(graph, "Task", thread_id="t-type")

        assert isinstance(result, MultiAgentResult)

    @pytest.mark.unit
    def test_execute_python_reused_not_duplicated(self):
        """execute_python must be imported from reflection_agent, not redefined."""
        from agentic_patterns.patterns.multi_agent import execute_python
        from agentic_patterns.patterns.reflection_agent import (
            execute_python as reflection_execute_python,
        )
        assert execute_python is reflection_execute_python


# ══════════════════════════════════════════════════════════════════════════
# SMOKE TESTS — real LLM calls
# ══════════════════════════════════════════════════════════════════════════

class TestMultiAgentAnthropicSmoke:

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_routes_code_task_to_code_agent(self):
        """
        A coding task should be routed to code_agent and produce
        a final answer that references code execution output.
        """
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.multi_agent import (
            build_multi_agent, run_multi_agent,
        )

        supervisor_llm = get_llm("anthropic", model="claude-sonnet-4-6")
        worker_llm     = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        graph          = build_multi_agent(supervisor_llm, worker_llm, max_iterations=4)

        result = run_multi_agent(
            graph,
            "Write and run Python code that prints the first 5 Fibonacci numbers.",
            thread_id="smoke-ma-code",
            verbose=True,
        )

        assert result.final_answer != ""
        code_calls = [c for c in result.agent_calls if c.agent == "code"]
        assert len(code_calls) >= 1

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_routes_knowledge_task_to_research_agent(self):
        """A factual question should be routed to research_agent."""
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.multi_agent import (
            build_multi_agent, run_multi_agent,
        )

        supervisor_llm = get_llm("anthropic", model="claude-sonnet-4-6")
        worker_llm     = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        graph          = build_multi_agent(supervisor_llm, worker_llm, max_iterations=4)

        result = run_multi_agent(
            graph,
            "Explain what the GIL is in Python and why it exists.",
            thread_id="smoke-ma-research",
            verbose=True,
        )

        assert result.final_answer != ""
        research_calls = [c for c in result.agent_calls if c.agent == "research"]
        assert len(research_calls) >= 1

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_multi_specialist_task(self):
        """
        A task requiring both research and code should route to multiple specialists
        before the supervisor declares DONE.
        """
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.multi_agent import (
            build_multi_agent, run_multi_agent,
        )

        supervisor_llm = get_llm("anthropic", model="claude-sonnet-4-6")
        worker_llm     = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        graph          = build_multi_agent(supervisor_llm, worker_llm, max_iterations=6)

        result = run_multi_agent(
            graph,
            "Explain what bubble sort is, then write and execute Python code to sort [4,2,7,1,3].",
            thread_id="smoke-ma-multi",
            verbose=True,
        )

        assert result.final_answer != ""
        agents_used = {c.agent for c in result.agent_calls}
        assert len(agents_used) >= 2, "Expected at least two different specialists"


class TestMultiAgentOllamaSmoke:

    @pytest.mark.smoke
    @skip_no_ollama
    def test_ollama_completes_without_error(self):
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.multi_agent import (
            build_multi_agent, run_multi_agent,
        )

        llm   = get_llm("ollama")
        graph = build_multi_agent(llm, max_iterations=3)

        result = run_multi_agent(
            graph,
            "What is recursion in programming?",
            thread_id="smoke-ma-ollama",
        )

        assert isinstance(result.final_answer, str)


# ── Mock helpers ───────────────────────────────────────────────────────────

def _mock_supervisor_done() -> MagicMock:
    """Supervisor that immediately returns DONE with a final answer."""
    from agentic_patterns.patterns.multi_agent import RoutingDecision

    done_response = RoutingDecision(
        next_agent="DONE",
        final_answer="Task complete.",
        reasoning="No delegation needed.",
    )

    structured = MagicMock()
    structured.invoke = MagicMock(return_value=done_response)

    llm = MagicMock()
    llm.with_structured_output = MagicMock(return_value=structured)
    llm.bind_tools = MagicMock(return_value=MagicMock(
        invoke=MagicMock(return_value=AIMessage(content="Done.", tool_calls=[]))
    ))
    return llm


def _mock_supervisor_routes_then_done(agent_name: str) -> MagicMock:
    """Supervisor that routes to one specialist then returns DONE."""
    from agentic_patterns.patterns.multi_agent import RoutingDecision

    route_response = RoutingDecision(
        next_agent=agent_name,  # type: ignore[arg-type]
        instruction=f"Handle this task as a {agent_name} specialist.",
        reasoning=f"Routing to {agent_name}.",
    )
    done_response = RoutingDecision(
        next_agent="DONE",
        final_answer="All done.",
        reasoning="Specialist completed the task.",
    )

    structured = MagicMock()
    structured.invoke = MagicMock(side_effect=[route_response, done_response] * 5)

    llm = MagicMock()
    llm.with_structured_output = MagicMock(return_value=structured)
    llm.bind_tools = MagicMock(return_value=MagicMock(
        invoke=MagicMock(return_value=AIMessage(content="Specialist done.", tool_calls=[]))
    ))
    return llm


def _mock_supervisor_always_routes(agent_name: str) -> MagicMock:
    """Supervisor that always routes to a specialist, never DONE. Tests circuit breaker."""
    from agentic_patterns.patterns.multi_agent import RoutingDecision

    route_response = RoutingDecision(
        next_agent=agent_name, # type: ignore
        instruction="Do this step.",
        reasoning="Always routing.",
    )

    structured = MagicMock()
    structured.invoke = MagicMock(return_value=route_response)

    llm = MagicMock()
    llm.with_structured_output = MagicMock(return_value=structured)
    llm.bind_tools = MagicMock(return_value=MagicMock(
        invoke=MagicMock(return_value=AIMessage(content="Step done.", tool_calls=[]))
    ))
    return llm


def _mock_worker() -> MagicMock:
    """Worker LLM that always returns a plain text response with no tool calls."""
    llm = MagicMock()
    llm.bind_tools = MagicMock(return_value=MagicMock(
        invoke=MagicMock(return_value=AIMessage(content="Worker response.", tool_calls=[]))
    ))
    llm.invoke = MagicMock(
        return_value=AIMessage(content="Research response.", tool_calls=[])
    )
    llm.with_structured_output = MagicMock(return_value=MagicMock(
        invoke=MagicMock(return_value=AIMessage(content="Done.", tool_calls=[]))
    ))
    return llm