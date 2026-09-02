"""
tests/test_react_agent.py
==========================
Tests for src/patterns/react_agent.py

TEST LAYERS
-----------
  Unit tests  — graph structure, routing logic, no LLM calls
  Smoke tests — real end-to-end calls (skipped if keys/Ollama missing)

VERSIONS TESTED
---------------
  langgraph      >= 0.3.0
  langchain-core >= 0.3.0
  pytest         >= 8.0.0
"""

import os
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig


# ── Shared test tools ──────────────────────────────────────────────────────

@tool
def add(a: int, b: int) -> int:
    """Add two integers and return the result."""
    return a + b


@tool
def greet(name: str) -> str:
    """Return a greeting for the given name."""
    return f"Hello, {name}!"


# ── Connectivity helpers (reused from test_llm.py pattern) ────────────────

def _has_env(key: str) -> bool:
    return bool(os.getenv(key))


def _ollama_reachable() -> bool:
    import urllib.request
    base_url = os.getenv("OLLAMA_BASE_URL", "http://aix.veritaq.net:11434")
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
# UNIT TESTS — graph structure and routing (no LLM calls)
# ══════════════════════════════════════════════════════════════════════════

class TestBuildReactAgent:
    """Tests for build_react_agent() graph structure."""

    @pytest.mark.unit
    def test_graph_compiles_without_error(self):
        """build_react_agent() should return a compiled graph without raising."""
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.react_agent import build_react_agent

        llm = get_llm("ollama") if _ollama_reachable() else _mock_llm()
        graph = build_react_agent(llm, tools=[add, greet])
        assert graph is not None

    @pytest.mark.unit
    def test_graph_has_agent_and_tools_nodes(self):
        """Compiled graph must contain 'agent' and 'tools' nodes."""
        from agentic_patterns.patterns.react_agent import build_react_agent

        llm = _mock_llm()
        graph = build_react_agent(llm, tools=[add])

        node_names = set(graph.get_graph().nodes.keys())
        assert "agent" in node_names
        assert "tools" in node_names

    @pytest.mark.unit
    def test_graph_accepts_empty_tools_list(self):
        """
        An agent with no tools is valid — it just never routes to the tools node.
        Useful for pure conversational agents.
        """
        from agentic_patterns.patterns.react_agent import build_react_agent

        llm = _mock_llm()
        graph = build_react_agent(llm, tools=[])
        assert graph is not None

    @pytest.mark.unit
    def test_custom_system_prompt_is_accepted(self):
        """build_react_agent() should accept a custom system prompt without error."""
        from agentic_patterns.patterns.react_agent import build_react_agent

        llm = _mock_llm()
        graph = build_react_agent(
            llm,
            tools=[add],
            system_prompt="You are a maths tutor. Show all working.",
        )
        assert graph is not None


class TestShouldContinueRouting:
    """
    Tests for the should_continue routing logic.

    We test the routing function in isolation by importing it from the
    module via a helper so we do not need to compile a full graph.
    We mock the LLM responses to control what the agent sees.
    """

    @pytest.mark.unit
    def test_routes_to_tools_when_tool_calls_present(self):
        """
        When the last message is an AIMessage with tool_calls,
        the graph should route to the 'tools' node.
        """
        from agentic_patterns.patterns.react_agent import build_react_agent

        # Build a graph so we can extract the compiled structure
        llm = _mock_llm_with_tool_call()
        graph = build_react_agent(llm, tools=[add])

        # Invoke with a state that will produce a tool call
        config: RunnableConfig = {"configurable": {"thread_id": "test-routing"}}
        inputs = {"messages": [HumanMessage(content="add 2 and 3")]}
        result = graph.invoke(inputs, config=config)

        # The graph should have run through the tools node —
        # ToolMessages in the history prove it
        tool_messages = [
            m for m in result["messages"] if isinstance(m, ToolMessage)
        ]
        assert len(tool_messages) > 0, "Expected at least one ToolMessage in history"

    @pytest.mark.unit
    def test_ends_when_no_tool_calls(self):
        """
        When the LLM responds with plain text (no tool_calls),
        the graph should go straight to END.
        """
        from agentic_patterns.patterns.react_agent import build_react_agent

        llm = _mock_llm_final_answer("The answer is 42.")
        graph = build_react_agent(llm, tools=[add])

        config: RunnableConfig = {"configurable": {"thread_id": "test-end"}}
        inputs = {"messages": [HumanMessage(content="what is the answer?")]}
        result = graph.invoke(inputs, config=config)

        # No ToolMessages should exist — the graph went straight to END
        tool_messages = [
            m for m in result["messages"] if isinstance(m, ToolMessage)
        ]
        assert len(tool_messages) == 0


class TestMemoryPersistence:
    """Tests for MemorySaver-based multi-turn conversation memory."""

    @pytest.mark.unit
    def test_same_thread_accumulates_messages(self):
        """
        Two invocations on the same thread_id should accumulate messages.
        The second call's history should be longer than the first.
        """
        from agentic_patterns.patterns.react_agent import build_react_agent, run_react_agent

        llm = _mock_llm_final_answer("Got it.")
        graph = build_react_agent(llm, tools=[])

        result1 = run_react_agent(graph, "Hello", thread_id="mem-test")
        result2 = run_react_agent(graph, "How are you?", thread_id="mem-test")

        # Both calls should return valid AI responses
        assert result1 == "Got it."
        assert result2 == "Got it."

        # Retrieve state — note: get_state() returns the checkpoint before END,
        # so the final AIMessage from the most recent call may not be included.
        # We verify that prior messages accumulated correctly.
        config: RunnableConfig = {"configurable": {"thread_id": "mem-test"}}
        state = graph.get_state(config)
        messages = state.values["messages"]

        # At minimum: first human + first AI + second human must be present
        assert len(messages) >= 3
        assert messages[0].content == "Hello"
        assert messages[1].content == "Got it."
        assert messages[2].content == "How are you?"

    @pytest.mark.unit
    def test_different_threads_are_isolated(self):
        """
        Two different thread_ids must not share state.
        Messages from thread A must not appear in thread B.
        """
        from agentic_patterns.patterns.react_agent import build_react_agent, run_react_agent

        llm = _mock_llm_final_answer("Response.")
        graph = build_react_agent(llm, tools=[])

        run_react_agent(graph, "Thread A message", thread_id="thread-a")
        run_react_agent(graph, "Thread B message", thread_id="thread-b")

        config_a = {"configurable": {"thread_id": "thread-a"}}
        config_b = {"configurable": {"thread_id": "thread-b"}}

        state_a = graph.get_state(config_a)
        state_b = graph.get_state(config_b)

        messages_a = [m.content for m in state_a.values["messages"]]
        messages_b = [m.content for m in state_b.values["messages"]]

        assert "Thread A message" not in messages_b
        assert "Thread B message" not in messages_a


class TestRunReactAgent:
    """Tests for the run_react_agent() helper."""

    @pytest.mark.unit
    def test_returns_string(self):
        """run_react_agent() must always return a plain string."""
        from agentic_patterns.patterns.react_agent import build_react_agent, run_react_agent

        llm = _mock_llm_final_answer("Hello there!")
        graph = build_react_agent(llm, tools=[])

        result = run_react_agent(graph, "Hi")
        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.unit
    def test_stream_mode_returns_string(self):
        """run_react_agent() with stream=True must also return a plain string."""
        from agentic_patterns.patterns.react_agent import build_react_agent, run_react_agent

        llm = _mock_llm_final_answer("Streaming answer.")
        graph = build_react_agent(llm, tools=[])

        result = run_react_agent(graph, "Hi", stream=True)
        assert isinstance(result, str)


# ══════════════════════════════════════════════════════════════════════════
# SMOKE TESTS — real LLM calls
# ══════════════════════════════════════════════════════════════════════════

class TestReactAgentAnthropicSmoke:

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_anthropic_tool_call_executes(self):
        """
        Full end-to-end: Anthropic LLM should call the add tool when asked
        to compute a sum, and return the correct result in its final answer.
        """
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.react_agent import build_react_agent, run_react_agent

        llm = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        graph = build_react_agent(llm, tools=[add, greet])

        result = run_react_agent(graph, "What is 17 plus 25?", thread_id="smoke-anthropic-add")

        assert result
        assert "42" in result

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_anthropic_multi_turn_memory(self):
        """
        Second message in same thread should reference context from the first.
        """
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.react_agent import build_react_agent, run_react_agent

        llm = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        graph = build_react_agent(llm, tools=[greet])

        run_react_agent(graph, "My name is JT.", thread_id="smoke-memory")
        result = run_react_agent(graph, "What is my name?", thread_id="smoke-memory")

        assert "JT" in result


class TestReactAgentOllamaSmoke:

    @pytest.mark.smoke
    @skip_no_ollama
    def test_ollama_responds_without_error(self):
        """Ollama ReAct agent should complete without raising."""
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.react_agent import build_react_agent, run_react_agent

        llm = get_llm("ollama")
        graph = build_react_agent(llm, tools=[greet])

        result = run_react_agent(graph, "Say hello to Ada.", thread_id="smoke-ollama")
        assert isinstance(result, str)
        assert len(result) > 0


# ── Mock helpers ───────────────────────────────────────────────────────────
# These let unit tests control exactly what the LLM returns without any
# network calls. Pattern: mock bind_tools() to return the same mock LLM,
# then mock invoke() to return a controlled AIMessage.

def _mock_llm() -> MagicMock:
    """LLM that always returns a plain text final answer (no tool calls)."""
    llm = MagicMock()
    llm.bind_tools.return_value = llm
    llm.invoke.return_value = AIMessage(content="Mock response", tool_calls=[])
    return llm


def _mock_llm_final_answer(text: str) -> MagicMock:
    """LLM that returns a specific plain text answer and never calls tools."""
    llm = MagicMock()
    llm.bind_tools.return_value = llm
    llm.invoke.return_value = AIMessage(content=text, tool_calls=[])
    return llm


def _mock_llm_with_tool_call() -> MagicMock:
    """
    LLM that calls the 'add' tool once, then returns a final answer.

    invoke() is called twice:
      1st call -> returns AIMessage with a tool_call for 'add'
      2nd call -> returns AIMessage with the final plain text answer
    """
    llm = MagicMock()
    llm.bind_tools.return_value = llm
    llm.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[{
                "id":   "call_001",
                "name": "add",
                "args": {"a": 2, "b": 3},
                "type": "tool_call",
            }],
        ),
        AIMessage(content="The result is 5.", tool_calls=[]),
    ]
    return llm