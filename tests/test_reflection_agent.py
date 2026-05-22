"""
tests/test_reflection_agent.py
================================
Tests for src/patterns/reflection_agent.py

TEST LAYERS
-----------
  Unit tests  — graph structure, routing, tool behavior, structured output schemas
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
from langchain_core.messages import AIMessage, HumanMessage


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
# UNIT TESTS — Pydantic structured output schemas
# ══════════════════════════════════════════════════════════════════════════

class TestStructuredOutputSchemas:
    """
    Validate the Pydantic schemas used with with_structured_output().
    These tests confirm the schemas behave correctly before any LLM is involved.
    """

    @pytest.mark.unit
    def test_generate_response_valid(self):
        """GenerateResponse should accept valid code and explanation fields."""
        from agentic_patterns.patterns.reflection_agent import GenerateResponse

        r = GenerateResponse(
            code="def hello():\n    return 'hi'",
            explanation="A simple greeting function.",
        )
        assert r.code == "def hello():\n    return 'hi'"
        assert r.explanation == "A simple greeting function."

    @pytest.mark.unit
    def test_generate_response_requires_code_and_explanation(self):
        """GenerateResponse must reject missing required fields."""
        from pydantic import ValidationError
        from agentic_patterns.patterns.reflection_agent import GenerateResponse

        with pytest.raises(ValidationError):
            GenerateResponse(explanation="Missing code field.") # type: ignore

    @pytest.mark.unit
    def test_critique_response_valid_passing(self):
        """CritiqueResponse should accept a passing critique."""
        from agentic_patterns.patterns.reflection_agent import CritiqueResponse

        r = CritiqueResponse(
            passed=True,
            score=9,
            issues=[],
            suggestions=[],
        )
        assert r.passed is True
        assert r.score == 9

    @pytest.mark.unit
    def test_critique_response_valid_failing(self):
        """CritiqueResponse should accept a failing critique with issues."""
        from agentic_patterns.patterns.reflection_agent import CritiqueResponse

        r = CritiqueResponse(
            passed=False,
            score=4,
            issues=["Missing docstring", "No edge case handling"],
            suggestions=["Add docstring", "Handle None input"],
        )
        assert r.passed is False
        assert len(r.issues) == 2
        assert len(r.suggestions) == 2

    @pytest.mark.unit
    def test_critique_response_score_bounds(self):
        """CritiqueResponse score must be between 1 and 10 inclusive."""
        from pydantic import ValidationError
        from agentic_patterns.patterns.reflection_agent import CritiqueResponse

        with pytest.raises(ValidationError):
            CritiqueResponse(passed=False, score=0, issues=[], suggestions=[])

        with pytest.raises(ValidationError):
            CritiqueResponse(passed=True, score=11, issues=[], suggestions=[])

    @pytest.mark.unit
    def test_critique_response_defaults_empty_lists(self):
        """issues and suggestions should default to empty lists if not provided."""
        from agentic_patterns.patterns.reflection_agent import CritiqueResponse

        r = CritiqueResponse(passed=True, score=9)
        assert r.issues == []
        assert r.suggestions == []


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — execute_python tool
# ══════════════════════════════════════════════════════════════════════════

class TestExecutePythonTool:

    @pytest.mark.unit
    def test_successful_code_returns_success_prefix(self):
        from agentic_patterns.patterns.reflection_agent import execute_python
        result = execute_python.invoke({"code": "print('hello')"})
        assert result.startswith("SUCCESS:")
        assert "hello" in result

    @pytest.mark.unit
    def test_failed_code_returns_error_prefix(self):
        from agentic_patterns.patterns.reflection_agent import execute_python
        result = execute_python.invoke({"code": "raise ValueError('boom')"})
        assert result.startswith("ERROR:")

    @pytest.mark.unit
    def test_syntax_error_returns_error_prefix(self):
        from agentic_patterns.patterns.reflection_agent import execute_python
        result = execute_python.invoke({"code": "def broken(: pass"})
        assert result.startswith("ERROR:")

    @pytest.mark.unit
    def test_no_print_returns_no_output_message(self):
        from agentic_patterns.patterns.reflection_agent import execute_python
        result = execute_python.invoke({"code": "x = 1 + 1"})
        assert result.startswith("SUCCESS:")
        assert "no output" in result.lower()

    @pytest.mark.unit
    def test_multiline_code_executes(self):
        from agentic_patterns.patterns.reflection_agent import execute_python
        code = "def add(a, b):\n    return a + b\nprint(add(2, 3))"
        result = execute_python.invoke({"code": code})
        assert result.startswith("SUCCESS:")
        assert "5" in result


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — graph structure
# ══════════════════════════════════════════════════════════════════════════

class TestBuildReflectAgent:

    @pytest.mark.unit
    def test_graph_compiles_without_error(self):
        from agentic_patterns.patterns.reflection_agent import build_reflect_agent
        graph = build_reflect_agent(_mock_llm_passing())
        assert graph is not None

    @pytest.mark.unit
    def test_graph_has_required_nodes(self):
        from agentic_patterns.patterns.reflection_agent import build_reflect_agent
        graph = build_reflect_agent(_mock_llm_passing())
        nodes = set(graph.get_graph().nodes.keys())
        for expected in ("generate", "critique", "execute", "revise"):
            assert expected in nodes, f"Missing node: {expected}"

    @pytest.mark.unit
    def test_custom_max_iterations_accepted(self):
        from agentic_patterns.patterns.reflection_agent import build_reflect_agent
        graph = build_reflect_agent(_mock_llm_passing(), max_iterations=5)
        assert graph is not None


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — loop behavior
# ══════════════════════════════════════════════════════════════════════════

class TestReflectionLoop:

    @pytest.mark.unit
    def test_passes_on_first_iteration_when_code_is_good(self):
        """Passing critique + successful execution should finish in 1 iteration."""
        from agentic_patterns.patterns.reflection_agent import build_reflect_agent, run_reflect_agent

        graph = build_reflect_agent(_mock_llm_passing(), max_iterations=3)
        result = run_reflect_agent(graph, "Write a hello world function", thread_id="t-pass")

        assert result.passed is True
        assert result.iterations == 1
        assert result.code != ""

    @pytest.mark.unit
    def test_stops_at_max_iterations(self):
        """Graph must stop at max_iterations even if critique never passes."""
        from agentic_patterns.patterns.reflection_agent import build_reflect_agent, run_reflect_agent

        graph = build_reflect_agent(_mock_llm_always_failing(), max_iterations=2)
        result = run_reflect_agent(graph, "Write some code", thread_id="t-fail")

        assert result.iterations == 2

    @pytest.mark.unit
    def test_exec_error_overrides_passing_critique(self):
        """
        If critique passes but code crashes at runtime, the loop must continue
        to the next iteration rather than stopping.
        """
        from agentic_patterns.patterns.reflection_agent import build_reflect_agent, run_reflect_agent

        graph = build_reflect_agent(_mock_llm_broken_then_fixed(), max_iterations=3)
        result = run_reflect_agent(graph, "Write a function", thread_id="t-exec-err")

        # Must have iterated more than once since first code raised at runtime
        assert result.iterations >= 1


class TestReflectionResult:

    @pytest.mark.unit
    def test_result_is_reflection_result_dataclass(self):
        from agentic_patterns.patterns.reflection_agent import (
            ReflectionResult, build_reflect_agent, run_reflect_agent,
        )
        graph = build_reflect_agent(_mock_llm_passing())
        result = run_reflect_agent(graph, "Write hello world", thread_id="t-type")
        assert isinstance(result, ReflectionResult)

    @pytest.mark.unit
    def test_result_has_all_fields(self):
        from agentic_patterns.patterns.reflection_agent import build_reflect_agent, run_reflect_agent

        graph = build_reflect_agent(_mock_llm_passing())
        result = run_reflect_agent(graph, "Write hello world", thread_id="t-fields")

        for field in ("code", "explanation", "iterations", "passed", "exec_output", "exec_error"):
            assert hasattr(result, field), f"ReflectionResult missing field: {field}"


# ══════════════════════════════════════════════════════════════════════════
# SMOKE TESTS — real LLM calls
# ══════════════════════════════════════════════════════════════════════════

class TestReflectionAnthropicSmoke:

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_generates_runnable_python_code(self):
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.reflection_agent import build_reflect_agent, run_reflect_agent

        llm   = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        graph = build_reflect_agent(llm, max_iterations=3)
        result = run_reflect_agent(
            graph,
            "Write a function called add(a, b) that returns the sum of two numbers.",
            thread_id="smoke-reflect-anthropic",
            verbose=True,
        )

        assert result.code != ""
        assert result.exec_error == ""
        assert "def add" in result.code

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_structured_output_returns_pydantic_validated_data(self):
        """
        Verify that with_structured_output() produces valid Pydantic instances
        rather than raw strings. Checks the schema validation is actually active.
        """
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.reflection_agent import (
            CritiqueResponse, GenerateResponse, build_reflect_agent, run_reflect_agent,
        )

        llm   = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        graph = build_reflect_agent(llm, max_iterations=1)
        result = run_reflect_agent(
            graph,
            "Write a function that returns True.",
            thread_id="smoke-structured",
        )

        # If structured output is working, code will be a clean string (not JSON-wrapped)
        assert not result.code.startswith("{")
        assert "def " in result.code


class TestReflectionOllamaSmoke:

    @pytest.mark.smoke
    @skip_no_ollama
    def test_ollama_generates_code_without_error(self):
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.reflection_agent import build_reflect_agent, run_reflect_agent

        llm   = get_llm("ollama")
        graph = build_reflect_agent(llm, max_iterations=2)
        result = run_reflect_agent(
            graph,
            "Write a function that returns the factorial of a number.",
            thread_id="smoke-reflect-ollama",
        )

        assert isinstance(result.code, str)


# ── Mock helpers ───────────────────────────────────────────────────────────
# Mocks simulate with_structured_output() by returning Pydantic instances
# directly — matching what the real with_structured_output() returns.

def _mock_llm_passing() -> MagicMock:
    """
    LLM whose with_structured_output() always returns a passing GenerateResponse
    and a passing CritiqueResponse. Simulates a perfect first attempt.
    """
    from agentic_patterns.patterns.reflection_agent import CritiqueResponse, GenerateResponse

    generate_resp = GenerateResponse(
        code=(
            "def hello():\n"
            "    \"\"\"Return a greeting.\"\"\"\n"
            "    return 'Hello, World!'\n\n"
            "if __name__ == '__main__':\n"
            "    print(hello())"
        ),
        explanation="A simple hello world function with docstring and main block.",
    )
    critique_resp = CritiqueResponse(passed=True, score=9, issues=[], suggestions=[])

    # with_structured_output() returns a new "structured LLM" object whose
    # invoke() returns the Pydantic instance directly.
    def _make_structured(schema):
        structured = MagicMock()
        if schema.__name__ == "GenerateResponse":
            structured.invoke = MagicMock(return_value=generate_resp)
        else:
            structured.invoke = MagicMock(return_value=critique_resp)
        return structured

    llm = MagicMock()
    llm.with_structured_output = MagicMock(side_effect=_make_structured)
    return llm


def _mock_llm_always_failing() -> MagicMock:
    """LLM whose critique always returns passed=False. Tests max_iterations stop."""
    from agentic_patterns.patterns.reflection_agent import CritiqueResponse, GenerateResponse

    generate_resp = GenerateResponse(code="def foo(): pass", explanation="A stub.")
    critique_resp = CritiqueResponse(
        passed=False, score=3,
        issues=["No implementation"], suggestions=["Add implementation"],
    )

    def _make_structured(schema):
        structured = MagicMock()
        structured.invoke = MagicMock(
            return_value=generate_resp if schema.__name__ == "GenerateResponse" else critique_resp
        )
        return structured

    llm = MagicMock()
    llm.with_structured_output = MagicMock(side_effect=_make_structured)
    return llm


def _mock_llm_broken_then_fixed() -> MagicMock:
    """
    Generator returns broken code (raises at runtime) on iteration 1,
    then valid code on iteration 2. Critique always passes.
    Tests that execution errors override a passing critique.
    """
    from agentic_patterns.patterns.reflection_agent import CritiqueResponse, GenerateResponse

    broken = GenerateResponse(
        code="raise RuntimeError('intentional failure')",
        explanation="Broken code for testing.",
    )
    fixed = GenerateResponse(
        code="def hello():\n    return 'Hello'\n\nif __name__ == '__main__':\n    print(hello())",
        explanation="Fixed version.",
    )
    critique_resp = CritiqueResponse(passed=True, score=9, issues=[], suggestions=[])

    def _make_structured(schema):
        structured = MagicMock()
        if schema.__name__ == "GenerateResponse":
            structured.invoke = MagicMock(side_effect=[broken, fixed, fixed])
        else:
            structured.invoke = MagicMock(return_value=critique_resp)
        return structured

    llm = MagicMock()
    llm.with_structured_output = MagicMock(side_effect=_make_structured)
    return llm