"""
tests/test_hitl_agent.py
==========================
Tests for src/agentic_patterns/patterns/hitl_agent.py

TEST LAYERS
-----------
  Unit tests  — schemas, graph structure, risk threshold logic,
                auto-approval, interrupt/resume with mock callback
  Smoke tests — real LLM calls (skipped if keys/Ollama missing)

KEY TESTING PATTERN: programmatic approval_callback
-----------------------------------------------------
interrupt() pauses the graph and surfaces an ApprovalRequest.
In tests we pass a programmatic approval_callback function that
returns ApprovalDecision without stdin — simulating the human.
This lets us test the full interrupt/resume cycle automatically.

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
from langchain_core.messages import AIMessage

# Load .env BEFORE skip conditions are evaluated (they run at module import time)
load_dotenv(override=True)


# ── Connectivity helpers ───────────────────────────────────────────────────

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


# ── Programmatic approval callbacks ────────────────────────────────────────

def _always_approve(request):
    from agentic_patterns.patterns.hitl_agent import ApprovalDecision
    return ApprovalDecision(approved=True, justification="auto-approved in test")


def _always_reject(request):
    from agentic_patterns.patterns.hitl_agent import ApprovalDecision
    return ApprovalDecision(approved=False, feedback="rejected in test")


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — Pydantic schemas
# ══════════════════════════════════════════════════════════════════════════

class TestStructuredOutputSchemas:

    @pytest.mark.unit
    def test_action_proposal_valid(self):
        from agentic_patterns.patterns.hitl_agent import ActionProposal
        p = ActionProposal(
            action="Run a read-only query",
            tool_name="execute_python",
            tool_args={"code": "print('hello')"},
            risk_level="LOW",
            risk_reason="Read-only, no side effects.",
        )
        assert p.risk_level == "LOW"
        assert p.is_final is False

    @pytest.mark.unit
    def test_action_proposal_invalid_risk_rejected(self):
        from pydantic import ValidationError
        from agentic_patterns.patterns.hitl_agent import ActionProposal
        with pytest.raises(ValidationError):
            ActionProposal(
                action="Do something", tool_name="none",
                risk_level="EXTREME", risk_reason="test", # type: ignore
            )

    @pytest.mark.unit
    def test_action_proposal_is_final(self):
        from agentic_patterns.patterns.hitl_agent import ActionProposal
        p = ActionProposal(
            action="Summarise", tool_name="none", risk_level="LOW",
            risk_reason="No tool.", is_final=True, final_answer="Done.",
        )
        assert p.is_final is True
        assert p.final_answer == "Done."

    @pytest.mark.unit
    def test_replanner_decision_complete(self):
        from agentic_patterns.patterns.hitl_agent import ReplannerDecision
        d = ReplannerDecision(is_complete=True, final_answer="Done.")
        assert d.is_complete is True

    @pytest.mark.unit
    def test_replanner_decision_not_complete(self):
        from agentic_patterns.patterns.hitl_agent import ReplannerDecision
        d = ReplannerDecision(is_complete=False, next_action="Run tests.")
        assert d.is_complete is False
        assert d.final_answer == ""


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — ApprovalRequest and ApprovalDecision
# ══════════════════════════════════════════════════════════════════════════

class TestApprovalDataclasses:

    @pytest.mark.unit
    def test_approval_request_fields(self):
        from agentic_patterns.patterns.hitl_agent import ApprovalRequest
        r = ApprovalRequest(
            action="Delete a file",
            tool_name="execute_python",
            tool_args={"code": "os.remove('x.txt')"},
            risk_level="HIGH",
            risk_reason="File deletion is irreversible.",
        )
        assert r.risk_level == "HIGH"
        assert r.thread_id == "unknown"  # default

    @pytest.mark.unit
    def test_approval_decision_approved(self):
        from agentic_patterns.patterns.hitl_agent import ApprovalDecision
        d = ApprovalDecision(approved=True, justification="OK.")
        assert d.approved is True
        assert d.edited_args is None

    @pytest.mark.unit
    def test_approval_decision_rejected(self):
        from agentic_patterns.patterns.hitl_agent import ApprovalDecision
        d = ApprovalDecision(approved=False, feedback="Too risky.")
        assert d.approved is False

    @pytest.mark.unit
    def test_approval_decision_edited(self):
        from agentic_patterns.patterns.hitl_agent import ApprovalDecision
        d = ApprovalDecision(approved=True, edited_args={"code": "print('safe')"})
        assert d.edited_args == {"code": "print('safe')"}


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — graph structure
# ══════════════════════════════════════════════════════════════════════════

class TestBuildHitlAgent:

    @pytest.mark.unit
    def test_graph_compiles(self):
        from agentic_patterns.patterns.hitl_agent import build_hitl_agent
        graph = build_hitl_agent(_mock_llm_low_risk_final())
        assert graph is not None

    @pytest.mark.unit
    def test_graph_has_required_nodes(self):
        from agentic_patterns.patterns.hitl_agent import build_hitl_agent
        graph = build_hitl_agent(_mock_llm_low_risk_final())
        nodes = set(graph.get_graph().nodes.keys())
        for expected in ("planner", "risk_gate", "executor", "replanner"):
            assert expected in nodes, f"Missing node: {expected}"

    @pytest.mark.unit
    def test_all_risk_thresholds_accepted(self):
        from agentic_patterns.patterns.hitl_agent import build_hitl_agent
        for threshold in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
            graph = build_hitl_agent(_mock_llm_low_risk_final(), risk_threshold=threshold)
            assert graph is not None

    @pytest.mark.unit
    def test_custom_max_iterations_accepted(self):
        from agentic_patterns.patterns.hitl_agent import build_hitl_agent
        graph = build_hitl_agent(_mock_llm_low_risk_final(), max_iterations=10)
        assert graph is not None


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — risk threshold logic
# ══════════════════════════════════════════════════════════════════════════

class TestRiskThreshold:

    @pytest.mark.unit
    def test_risk_order_is_correct(self):
        from agentic_patterns.patterns.hitl_agent import _RISK_ORDER
        assert _RISK_ORDER["LOW"] < _RISK_ORDER["MEDIUM"]
        assert _RISK_ORDER["MEDIUM"] < _RISK_ORDER["HIGH"]
        assert _RISK_ORDER["HIGH"] < _RISK_ORDER["CRITICAL"]

    @pytest.mark.unit
    def test_low_risk_auto_approved_no_interrupt(self):
        """LOW risk with threshold=MEDIUM must auto-approve — no interrupts."""
        from agentic_patterns.patterns.hitl_agent import build_hitl_agent, run_hitl_agent

        graph = build_hitl_agent(_mock_llm_low_risk_final(), risk_threshold="MEDIUM")
        result = run_hitl_agent(
            graph, "Safe task", thread_id="t-auto",
            approval_callback=_always_approve,
        )
        assert result.interrupts == 0
        assert any(e.decision == "auto_approved" for e in result.audit_trail)

    @pytest.mark.unit
    def test_high_risk_triggers_interrupt(self):
        """HIGH risk with threshold=MEDIUM must trigger an interrupt."""
        from agentic_patterns.patterns.hitl_agent import build_hitl_agent, run_hitl_agent

        graph = build_hitl_agent(
            _mock_llm_high_risk_then_final(),
            risk_threshold="MEDIUM",
            max_iterations=4,
        )
        result = run_hitl_agent(
            graph, "Risky task", thread_id="t-interrupt",
            approval_callback=_always_approve,
        )
        assert result.interrupts >= 1

    @pytest.mark.unit
    def test_rejected_action_recorded_in_audit(self):
        """Rejected action must appear in audit trail with decision='rejected'."""
        call_count = {"n": 0}

        def reject_once_then_approve(request):
            from agentic_patterns.patterns.hitl_agent import ApprovalDecision
            call_count["n"] += 1
            if call_count["n"] == 1:
                return ApprovalDecision(approved=False, feedback="Too risky")
            return ApprovalDecision(approved=True)

        from agentic_patterns.patterns.hitl_agent import build_hitl_agent, run_hitl_agent

        graph = build_hitl_agent(
            _mock_llm_high_risk_then_final(),
            risk_threshold="MEDIUM",
            max_iterations=6,
        )
        result = run_hitl_agent(
            graph, "Risky task", thread_id="t-reject",
            approval_callback=reject_once_then_approve,
        )
        assert any(e.decision == "rejected" for e in result.audit_trail)


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — HitlResult
# ══════════════════════════════════════════════════════════════════════════

class TestHitlResult:

    @pytest.mark.unit
    def test_result_is_hitl_result_dataclass(self):
        from agentic_patterns.patterns.hitl_agent import (
            HitlResult, build_hitl_agent, run_hitl_agent,
        )
        graph  = build_hitl_agent(_mock_llm_low_risk_final())
        result = run_hitl_agent(
            graph, "Safe task", thread_id="t-type",
            approval_callback=_always_approve,
        )
        assert isinstance(result, HitlResult)

    @pytest.mark.unit
    def test_audit_trail_contains_audit_entries(self):
        from agentic_patterns.patterns.hitl_agent import (
            AuditEntry, build_hitl_agent, run_hitl_agent,
        )
        graph  = build_hitl_agent(_mock_llm_low_risk_final())
        result = run_hitl_agent(
            graph, "Safe task", thread_id="t-audit",
            approval_callback=_always_approve,
        )
        assert all(isinstance(e, AuditEntry) for e in result.audit_trail)

    @pytest.mark.unit
    def test_execute_python_reused_not_duplicated(self):
        from agentic_patterns.patterns.hitl_agent import execute_python
        from agentic_patterns.patterns.reflection_agent import execute_python as ref_ep
        assert execute_python is ref_ep


# ══════════════════════════════════════════════════════════════════════════
# SMOKE TESTS — real LLM calls
# ══════════════════════════════════════════════════════════════════════════

class TestHitlAnthropicSmoke:

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_low_risk_completes_without_interrupt(self):
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.hitl_agent import build_hitl_agent, run_hitl_agent

        llm   = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        graph = build_hitl_agent(llm, risk_threshold="HIGH", max_iterations=4)
        result = run_hitl_agent(
            graph,
            goal="Write and execute Python code that prints 'Hello from HITL'.",
            thread_id="smoke-hitl-low",
            approval_callback=_always_approve,
            verbose=True,
        )
        assert result.final_answer != ""
        assert result.success is True

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_audit_trail_populated(self):
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.hitl_agent import build_hitl_agent, run_hitl_agent

        llm   = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        graph = build_hitl_agent(llm, risk_threshold="HIGH", max_iterations=4)
        result = run_hitl_agent(
            graph,
            goal="Use the execute_python tool to print the numbers 1 to 3.",
            thread_id="smoke-hitl-audit",
            approval_callback=_always_approve,
        )
        assert len(result.audit_trail) >= 1
        for entry in result.audit_trail:
            assert entry.risk_level in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
            assert entry.decision in ("auto_approved", "approved", "edited", "rejected")


class TestHitlOllamaSmoke:

    @pytest.mark.smoke
    @skip_no_ollama
    def test_ollama_completes(self):
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.hitl_agent import build_hitl_agent, run_hitl_agent

        llm   = get_llm("ollama")
        graph = build_hitl_agent(llm, risk_threshold="HIGH", max_iterations=3)
        result = run_hitl_agent(
            graph,
            goal="Write a Python function that returns 42.",
            thread_id="smoke-hitl-ollama",
            approval_callback=_always_approve,
        )
        assert isinstance(result.final_answer, str)


# ── Mock helpers ───────────────────────────────────────────────────────────

def _mock_llm_low_risk_final() -> MagicMock:
    """Planner: LOW risk action then is_final. Replanner: complete."""
    from agentic_patterns.patterns.hitl_agent import ActionProposal, ReplannerDecision

    proposal = ActionProposal(
        action="Run safe code", tool_name="execute_python",
        tool_args={"code": "print('hello')"}, risk_level="LOW",
        risk_reason="Read-only.",
    )
    final_p = ActionProposal(
        action="Summarise", tool_name="none", risk_level="LOW",
        risk_reason="No tool.", is_final=True, final_answer="Task complete.",
    )
    replanner_r = ReplannerDecision(is_complete=True, final_answer="Task complete.")

    def _make_structured(schema, **kwargs):
        s = MagicMock()
        if schema.__name__ == "ActionProposal":
            s.invoke = MagicMock(side_effect=[proposal, final_p] * 5)
        else:
            s.invoke = MagicMock(return_value=replanner_r)
        return s

    llm = MagicMock()
    llm.with_structured_output = MagicMock(side_effect=_make_structured)
    llm.bind_tools = MagicMock(return_value=MagicMock(
        invoke=MagicMock(return_value=AIMessage(content="Done.", tool_calls=[]))
    ))
    return llm


def _mock_llm_high_risk_then_final() -> MagicMock:
    """Planner: HIGH risk action (triggers interrupt) then is_final. Replanner: complete."""
    from agentic_patterns.patterns.hitl_agent import ActionProposal, ReplannerDecision

    high_p = ActionProposal(
        action="Delete temporary files", tool_name="execute_python",
        tool_args={"code": "import os; os.remove('/tmp/test.txt')"},
        risk_level="HIGH", risk_reason="File deletion is irreversible.",
    )
    final_p = ActionProposal(
        action="Report completion", tool_name="none", risk_level="LOW",
        risk_reason="No side effects.", is_final=True,
        final_answer="Files cleaned up.",
    )
    replanner_r = ReplannerDecision(is_complete=True, final_answer="Done.")

    def _make_structured(schema, **kwargs):
        s = MagicMock()
        if schema.__name__ == "ActionProposal":
            s.invoke = MagicMock(side_effect=[high_p, final_p] * 5)
        else:
            s.invoke = MagicMock(return_value=replanner_r)
        return s

    llm = MagicMock()
    llm.with_structured_output = MagicMock(side_effect=_make_structured)
    llm.bind_tools = MagicMock(return_value=MagicMock(
        invoke=MagicMock(return_value=AIMessage(content="Done.", tool_calls=[]))
    ))
    return llm
