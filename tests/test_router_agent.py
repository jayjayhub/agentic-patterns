"""
tests/test_router_agent.py
============================
Tests for src/agentic_patterns/patterns/router_agent.py

TEST LAYERS
-----------
  Unit tests  — schema validation, route registry, graph structure,
                routing logic, custom routes, fallback behavior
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
from langchain_core.messages import AIMessage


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
# UNIT TESTS — RouteDecision schema
# ══════════════════════════════════════════════════════════════════════════

class TestRouteDecisionSchema:

    @pytest.mark.unit
    def test_valid_route_decision(self):
        from agentic_patterns.patterns.router_agent import RouteDecision

        d = RouteDecision(intent="technical", confidence=0.95, reasoning="Technical question.")
        assert d.intent == "technical"
        assert d.confidence == 0.95

    @pytest.mark.unit
    def test_confidence_bounds(self):
        from pydantic import ValidationError
        from agentic_patterns.patterns.router_agent import RouteDecision

        with pytest.raises(ValidationError):
            RouteDecision(intent="x", confidence=1.5, reasoning="test")

        with pytest.raises(ValidationError):
            RouteDecision(intent="x", confidence=-0.1, reasoning="test")

    @pytest.mark.unit
    def test_confidence_boundary_values(self):
        from agentic_patterns.patterns.router_agent import RouteDecision

        RouteDecision(intent="x", confidence=0.0, reasoning="uncertain")
        RouteDecision(intent="x", confidence=1.0, reasoning="certain")


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — Route and RouterResult dataclasses
# ══════════════════════════════════════════════════════════════════════════

class TestRouteDataclass:

    @pytest.mark.unit
    def test_route_fields(self):
        from agentic_patterns.patterns.router_agent import Route

        r = Route(
            name="technical",
            description="Technical questions.",
            handler=lambda q, llm: "answer",
        )
        assert r.name == "technical"
        assert r.system_prompt == ""   # default

    @pytest.mark.unit
    def test_router_result_fields(self):
        from agentic_patterns.patterns.router_agent import RouterResult

        result = RouterResult(
            user_input="How do I reset my password?",
            intent="technical",
            confidence=0.9,
            reasoning="Password reset is a technical task.",
            response="Go to Settings > Security > Reset Password.",
            handler_name="technical",
        )
        assert result.intent == "technical"
        assert result.confidence == 0.9


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — default_routes
# ══════════════════════════════════════════════════════════════════════════

class TestDefaultRoutes:

    @pytest.mark.unit
    def test_default_routes_returns_four_routes(self):
        from agentic_patterns.patterns.router_agent import default_routes

        routes = default_routes()
        assert len(routes) == 4

    @pytest.mark.unit
    def test_default_route_names(self):
        from agentic_patterns.patterns.router_agent import default_routes

        names = {r.name for r in default_routes()}
        assert names == {"technical", "billing", "general", "out_of_scope"}

    @pytest.mark.unit
    def test_all_routes_have_handlers(self):
        from agentic_patterns.patterns.router_agent import default_routes

        for route in default_routes():
            assert callable(route.handler), f"Route '{route.name}' has no callable handler"

    @pytest.mark.unit
    def test_out_of_scope_handler_needs_no_llm(self):
        """out_of_scope handler is a lambda that ignores the llm argument."""
        from agentic_patterns.patterns.router_agent import default_routes

        out_of_scope = next(r for r in default_routes() if r.name == "out_of_scope")
        result = out_of_scope.handler("Tell me a joke", None)
        assert isinstance(result, str)
        assert len(result) > 0


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — graph structure
# ══════════════════════════════════════════════════════════════════════════

class TestBuildRouter:

    @pytest.mark.unit
    def test_graph_compiles_with_default_routes(self):
        from agentic_patterns.patterns.router_agent import build_router

        graph = build_router(_mock_llm_routes("technical"))
        assert graph is not None

    @pytest.mark.unit
    def test_graph_has_classify_node(self):
        from agentic_patterns.patterns.router_agent import build_router

        graph = build_router(_mock_llm_routes("technical"))
        nodes = set(graph.get_graph().nodes.keys())
        assert "classify" in nodes

    @pytest.mark.unit
    def test_graph_has_handler_nodes_for_all_routes(self):
        from agentic_patterns.patterns.router_agent import build_router, default_routes

        graph = build_router(_mock_llm_routes("technical"))
        nodes = set(graph.get_graph().nodes.keys())

        for route in default_routes():
            expected = f"{route.name}_handler"
            assert expected in nodes, f"Missing handler node: {expected}"

    @pytest.mark.unit
    def test_invalid_fallback_route_raises(self):
        from agentic_patterns.patterns.router_agent import build_router

        with pytest.raises(ValueError, match="fallback_route"):
            build_router(_mock_llm_routes("technical"), fallback_route="nonexistent")

    @pytest.mark.unit
    def test_custom_routes_accepted(self):
        from agentic_patterns.patterns.router_agent import Route, build_router

        custom = [
            Route("qa", "Q&A questions", lambda q, llm: "answer"),
            Route("search", "Search requests", lambda q, llm: "results"),
        ]
        graph = build_router(_mock_llm_routes("qa"), routes=custom, fallback_route="qa")
        nodes = set(graph.get_graph().nodes.keys())
        assert "qa_handler" in nodes
        assert "search_handler" in nodes


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — routing behavior
# ══════════════════════════════════════════════════════════════════════════

class TestRoutingBehavior:

    @pytest.mark.unit
    def test_routes_to_correct_handler(self):
        """Input classified as 'technical' should use the technical handler."""
        from agentic_patterns.patterns.router_agent import (
            Route, build_router, run_router,
        )

        call_log = []

        def tracking_handler(user_input, llm):
            call_log.append("technical_called")
            return "Technical answer"

        routes = [
            Route("technical", "Tech questions", tracking_handler),
            Route("general",   "General",        lambda q, l: "General answer"),
        ]
        graph  = build_router(_mock_llm_routes("technical"), routes=routes, fallback_route="general")
        result = run_router(graph, "How do I fix this bug?", thread_id="t-route")

        assert "technical_called" in call_log
        assert result.intent == "technical"
        assert result.response == "Technical answer"

    @pytest.mark.unit
    def test_falls_back_on_unknown_intent(self):
        """If classifier returns unknown intent, fallback route must be used."""
        from agentic_patterns.patterns.router_agent import (
            Route, build_router, run_router,
        )

        routes = [
            Route("technical", "Tech", lambda q, l: "Tech"),
            Route("general",   "General", lambda q, l: "Fallback used"),
        ]
        # Mock returns an intent not in the route list
        graph  = build_router(
            _mock_llm_routes("completely_unknown"),
            routes=routes,
            fallback_route="general",
        )
        result = run_router(graph, "Some weird input", thread_id="t-fallback")

        assert result.handler_name == "general"
        assert result.response == "Fallback used"

    @pytest.mark.unit
    def test_result_contains_all_fields(self):
        from agentic_patterns.patterns.router_agent import (
            RouterResult, build_router, run_router,
        )

        graph  = build_router(_mock_llm_routes("general"))
        result = run_router(graph, "Hello", thread_id="t-fields")

        assert isinstance(result, RouterResult)
        assert result.user_input == "Hello"
        assert result.intent != ""
        assert isinstance(result.confidence, float)
        assert result.reasoning != ""
        assert result.response != ""
        assert result.handler_name != ""

    @pytest.mark.unit
    def test_confidence_score_in_result(self):
        from agentic_patterns.patterns.router_agent import build_router, run_router

        graph  = build_router(_mock_llm_routes("billing", confidence=0.87))
        result = run_router(graph, "What is the price?", thread_id="t-conf")

        assert result.confidence == pytest.approx(0.87, abs=0.01)


# ══════════════════════════════════════════════════════════════════════════
# SMOKE TESTS — real LLM calls
# ══════════════════════════════════════════════════════════════════════════

class TestRouterAnthropicSmoke:

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_technical_question_routes_to_technical(self):
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.router_agent import build_router, run_router

        llm    = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        graph  = build_router(llm)
        result = run_router(
            graph,
            "I'm getting a 404 error when calling your API. How do I fix it?",
            thread_id="smoke-router-tech",
        )

        assert result.intent == "technical"
        assert result.response != ""
        assert result.confidence > 0.5

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_billing_question_routes_to_billing(self):
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.router_agent import build_router, run_router

        llm    = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        graph  = build_router(llm)
        result = run_router(
            graph,
            "Why was I charged twice this month?",
            thread_id="smoke-router-billing",
        )

        assert result.intent == "billing"
        assert result.response != ""

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_out_of_scope_routes_correctly(self):
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.router_agent import build_router, run_router

        llm    = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        graph  = build_router(llm)
        result = run_router(
            graph,
            "What is the weather like in Tokyo today?",
            thread_id="smoke-router-oos",
        )

        assert result.intent == "out_of_scope"

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_custom_route_is_used(self):
        """A custom route added to the default set should be reachable."""
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.router_agent import (
            Route, build_router, default_routes, run_router,
        )

        llm    = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        routes = default_routes() + [
            Route(
                name="returns",
                description="Questions about returning products, refunds, and exchanges.",
                handler=lambda q, llm: "To return a product, visit our returns portal.",
            )
        ]
        graph  = build_router(llm, routes=routes)
        result = run_router(
            graph,
            "How do I return a product I bought last week?",
            thread_id="smoke-router-custom",
        )

        assert result.intent == "returns"
        assert "returns portal" in result.response


class TestRouterOllamaSmoke:

    @pytest.mark.smoke
    @skip_no_ollama
    def test_ollama_routes_without_error(self):
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.router_agent import build_router, run_router

        llm    = get_llm("ollama")
        graph  = build_router(llm)
        result = run_router(
            graph,
            "How do I cancel my subscription?",
            thread_id="smoke-router-ollama",
        )

        assert isinstance(result.response, str)
        assert isinstance(result.intent, str)


# ── Mock helpers ───────────────────────────────────────────────────────────

def _mock_llm_routes(intent: str, confidence: float = 0.9) -> MagicMock:
    """
    LLM mock that:
      - classifier returns the given intent via with_structured_output
      - plain invoke() returns a simple AIMessage for handler calls
    """
    from agentic_patterns.patterns.router_agent import RouteDecision

    decision = RouteDecision(
        intent=intent,
        confidence=confidence,
        reasoning=f"Classified as {intent} for testing.",
    )

    structured = MagicMock()
    structured.invoke = MagicMock(return_value=decision)

    llm = MagicMock()
    llm.with_structured_output = MagicMock(return_value=structured)
    llm.invoke = MagicMock(
        return_value=AIMessage(content=f"Response from {intent} handler.")
    )
    return llm