"""
tests/test_skill_library_agent.py
====================================
Tests for src/agentic_patterns/patterns/skill_library_agent.py

TEST LAYERS
-----------
  Unit tests  — Skill dataclass, SkillLibrary registration, selection logic,
                graph structure, result container — no LLM calls needed
  Smoke tests — real LLM calls with semantic and LLM-based selection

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
from langchain_core.tools import tool

# Load .env BEFORE skip conditions are evaluated (they run at module import time)
load_dotenv(override=True)


# ── Shared test tools ──────────────────────────────────────────────────────

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

@tool
def summarise_text(text: str) -> str:
    """Summarise a block of text into key points."""
    return f"Summary of: {text[:40]}"

@tool
def translate_text(text: str, language: str) -> str:
    """Translate text into the specified language."""
    return f"[{language}] {text}"

@tool
def read_file(path: str) -> str:
    """Read the contents of a file at the given path."""
    return f"Contents of {path}"

@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file at the given path."""
    return f"Written to {path}"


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


def _numpy_available() -> bool:
    try:
        import numpy  # noqa: F401
        return True
    except ImportError:
        return False


skip_no_anthropic = pytest.mark.skipif(
    not _has_env("ANTHROPIC_API_KEY"),
    reason="ANTHROPIC_API_KEY not set",
)
skip_no_openai = pytest.mark.skipif(
    not _has_env("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set",
)
skip_no_numpy = pytest.mark.skipif(
    not _numpy_available(),
    reason="numpy not installed — required for cosine similarity",
)
skip_no_ollama = pytest.mark.skipif(
    not _ollama_reachable(),
    reason="Ollama not reachable at localhost:11434",
)


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — Skill dataclass
# ══════════════════════════════════════════════════════════════════════════

class TestSkillDataclass:

    @pytest.mark.unit
    def test_skill_name_and_description(self):
        from agentic_patterns.patterns.skill_library_agent import Skill

        s = Skill(tool=add, category="math")
        assert s.name == "add"
        assert "Add" in s.description

    @pytest.mark.unit
    def test_skill_search_text_contains_all_parts(self):
        from agentic_patterns.patterns.skill_library_agent import Skill

        s = Skill(
            tool=add, category="math",
            tags=["arithmetic", "sum"],
        )
        text = s.search_text()
        assert "add" in text
        assert "math" in text
        assert "arithmetic" in text
        assert "sum" in text

    @pytest.mark.unit
    def test_skill_always_include_default_false(self):
        from agentic_patterns.patterns.skill_library_agent import Skill

        s = Skill(tool=add)
        assert s.always_include is False

    @pytest.mark.unit
    def test_skill_always_include_true(self):
        from agentic_patterns.patterns.skill_library_agent import Skill

        s = Skill(tool=add, always_include=True)
        assert s.always_include is True


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — SkillLibrary registration
# ══════════════════════════════════════════════════════════════════════════

class TestSkillLibraryRegistration:

    @pytest.mark.unit
    def test_register_single_skill(self):
        from agentic_patterns.patterns.skill_library_agent import Skill, SkillLibrary

        lib = SkillLibrary()
        lib.register(Skill(add))
        assert len(lib) == 1

    @pytest.mark.unit
    def test_register_many_skills(self):
        from agentic_patterns.patterns.skill_library_agent import Skill, SkillLibrary

        lib = SkillLibrary()
        lib.register_many([Skill(add), Skill(multiply), Skill(summarise_text)])
        assert len(lib) == 3

    @pytest.mark.unit
    def test_register_returns_self_for_chaining(self):
        from agentic_patterns.patterns.skill_library_agent import Skill, SkillLibrary

        lib = SkillLibrary()
        result = lib.register(Skill(add)).register(Skill(multiply))
        assert result is lib
        assert len(lib) == 2

    @pytest.mark.unit
    def test_all_tools_returns_base_tools(self):
        from langchain_core.tools import BaseTool
        from agentic_patterns.patterns.skill_library_agent import Skill, SkillLibrary

        lib = SkillLibrary()
        lib.register_many([Skill(add), Skill(multiply)])
        tools = lib.all_tools
        assert all(isinstance(t, BaseTool) for t in tools)

    @pytest.mark.unit
    def test_describe_shows_categories(self):
        from agentic_patterns.patterns.skill_library_agent import Skill, SkillLibrary

        lib = SkillLibrary()
        lib.register(Skill(add, category="math"))
        lib.register(Skill(summarise_text, category="text"))
        desc = lib.describe()
        assert "[math]" in desc
        assert "[text]" in desc


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — SkillLibrary LLM selection
# ══════════════════════════════════════════════════════════════════════════

class TestSkillLibraryLlmSelection:

    @pytest.mark.unit
    def test_llm_select_returns_relevant_skills(self):
        from agentic_patterns.patterns.skill_library_agent import (
            Skill, SkillLibrary, SkillSelection,
        )

        lib = SkillLibrary()
        lib.register_many([
            Skill(add,           category="math"),
            Skill(multiply,      category="math"),
            Skill(summarise_text, category="text"),
            Skill(translate_text, category="text"),
        ])

        # Mock LLM that selects math tools
        selection = SkillSelection(
            selected_tool_names=["add", "multiply"],
            reasoning="Math tools needed for arithmetic query.",
        )
        mock_structured = MagicMock()
        mock_structured.invoke = MagicMock(return_value=selection)
        mock_llm = MagicMock()
        mock_llm.with_structured_output = MagicMock(return_value=mock_structured)

        selected, reasoning = lib.llm_select("what is 2 plus 3?", mock_llm, top_k=3)

        names = [s.name for s in selected]
        assert "add" in names
        assert "multiply" in names
        assert "summarise_text" not in names

    @pytest.mark.unit
    def test_always_include_skills_always_present(self):
        from agentic_patterns.patterns.skill_library_agent import (
            Skill, SkillLibrary, SkillSelection,
        )

        lib = SkillLibrary()
        lib.register_many([
            Skill(add,           category="math", always_include=True),
            Skill(multiply,      category="math"),
            Skill(summarise_text, category="text"),
        ])

        selection = SkillSelection(
            selected_tool_names=["summarise_text"],
            reasoning="Text task.",
        )
        mock_structured = MagicMock()
        mock_structured.invoke = MagicMock(return_value=selection)
        mock_llm = MagicMock()
        mock_llm.with_structured_output = MagicMock(return_value=mock_structured)

        selected, _ = lib.llm_select("summarise this text", mock_llm, top_k=2)

        names = [s.name for s in selected]
        # add is always_include=True so must be present even for a text query
        assert "add" in names
        assert "summarise_text" in names

    @pytest.mark.unit
    def test_select_auto_uses_llm_when_no_index(self):
        """When no embeddings model is set, auto strategy must use LLM."""
        from agentic_patterns.patterns.skill_library_agent import (
            Skill, SkillLibrary, SkillSelection,
        )

        lib = SkillLibrary()   # no embeddings
        lib.register(Skill(add, category="math"))

        selection = SkillSelection(
            selected_tool_names=["add"],
            reasoning="Math needed.",
        )
        mock_structured = MagicMock()
        mock_structured.invoke = MagicMock(return_value=selection)
        mock_llm = MagicMock()
        mock_llm.with_structured_output = MagicMock(return_value=mock_structured)

        selected, _ = lib.select("add two numbers", llm=mock_llm, strategy="auto")
        assert any(s.name == "add" for s in selected)

    @pytest.mark.unit
    def test_select_without_llm_and_no_index_raises(self):
        """select() with no embeddings and no LLM must raise ValueError."""
        from agentic_patterns.patterns.skill_library_agent import Skill, SkillLibrary

        lib = SkillLibrary()
        lib.register(Skill(add))

        with pytest.raises(ValueError, match="llm="):
            lib.select("some query", llm=None, strategy="auto")


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — SkillLibrary semantic selection (fake embeddings)
# ══════════════════════════════════════════════════════════════════════════

class TestSkillLibrarySemanticSelection:

    @pytest.mark.unit
    def test_build_index_sets_indexed_flag(self):
        from agentic_patterns.patterns.skill_library_agent import Skill, SkillLibrary

        lib = SkillLibrary(embeddings=_fake_embeddings())
        lib.register(Skill(add)).build_index()
        assert lib._indexed is True

    @pytest.mark.unit
    def test_semantic_select_raises_without_index(self):
        from agentic_patterns.patterns.skill_library_agent import SkillLibrary

        lib = SkillLibrary()   # no embeddings, no index
        with pytest.raises(RuntimeError, match="build_index"):
            lib.semantic_select("some query")

    @pytest.mark.unit
    @skip_no_numpy
    def test_semantic_select_returns_top_k(self):
        from agentic_patterns.patterns.skill_library_agent import Skill, SkillLibrary

        lib = SkillLibrary(embeddings=_fake_embeddings())
        lib.register_many([
            Skill(add,            category="math"),
            Skill(multiply,       category="math"),
            Skill(summarise_text, category="text"),
            Skill(translate_text, category="text"),
            Skill(read_file,      category="io"),
            Skill(write_file,     category="io"),
        ])
        lib.build_index()

        selected = lib.semantic_select("calculate something", top_k=3)
        assert len(selected) <= 3

    @pytest.mark.unit
    def test_register_after_build_invalidates_index(self):
        from agentic_patterns.patterns.skill_library_agent import Skill, SkillLibrary

        lib = SkillLibrary(embeddings=_fake_embeddings())
        lib.register(Skill(add)).build_index()
        assert lib._indexed is True

        lib.register(Skill(multiply))
        assert lib._indexed is False   # must rebuild after new registration


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — graph structure
# ══════════════════════════════════════════════════════════════════════════

class TestBuildSkillAgent:

    @pytest.mark.unit
    def test_graph_compiles(self):
        from agentic_patterns.patterns.skill_library_agent import (
            Skill, SkillLibrary, build_skill_agent,
        )

        lib = SkillLibrary()
        lib.register_many([Skill(add), Skill(multiply)])
        graph = build_skill_agent(_mock_llm(), lib)
        assert graph is not None

    @pytest.mark.unit
    def test_graph_has_required_nodes(self):
        from agentic_patterns.patterns.skill_library_agent import (
            Skill, SkillLibrary, build_skill_agent,
        )

        lib = SkillLibrary()
        lib.register(Skill(add))
        graph = build_skill_agent(_mock_llm(), lib)
        nodes = set(graph.get_graph().nodes.keys())

        for expected in ("selector", "agent", "tools"):
            assert expected in nodes, f"Missing node: {expected}"

    @pytest.mark.unit
    def test_custom_top_k_accepted(self):
        from agentic_patterns.patterns.skill_library_agent import (
            Skill, SkillLibrary, build_skill_agent,
        )

        lib = SkillLibrary()
        lib.register(Skill(add))
        graph = build_skill_agent(_mock_llm(), lib, top_k=3)
        assert graph is not None


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — run_skill_agent
# ══════════════════════════════════════════════════════════════════════════

class TestRunSkillAgent:

    @pytest.mark.unit
    def test_returns_skill_agent_result(self):
        from agentic_patterns.patterns.skill_library_agent import (
            Skill, SkillAgentResult, SkillLibrary,
            build_skill_agent, run_skill_agent,
        )

        lib    = SkillLibrary()
        lib.register_many([Skill(add), Skill(multiply)])
        graph  = build_skill_agent(_mock_llm_with_selection(lib), lib)
        result = run_skill_agent(graph, lib, "add 2 and 3", thread_id="t-result")

        assert isinstance(result, SkillAgentResult)
        assert result.user_input == "add 2 and 3"
        assert isinstance(result.response, str)
        assert isinstance(result.total_skills, int)

    @pytest.mark.unit
    def test_total_skills_matches_library_size(self):
        from agentic_patterns.patterns.skill_library_agent import (
            Skill, SkillLibrary, build_skill_agent, run_skill_agent,
        )

        lib = SkillLibrary()
        lib.register_many([Skill(add), Skill(multiply), Skill(summarise_text)])
        graph = build_skill_agent(_mock_llm_with_selection(lib), lib)
        result = run_skill_agent(graph, lib, "help", thread_id="t-total")

        assert result.total_skills == 3


# ══════════════════════════════════════════════════════════════════════════
# SMOKE TESTS — real LLM, LLM-based selection (no embeddings needed)
# ══════════════════════════════════════════════════════════════════════════

class TestSkillAgentAnthropicSmoke:

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_llm_selection_chooses_math_tools(self):
        """LLM should select math tools for an arithmetic query."""
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.skill_library_agent import (
            Skill, SkillLibrary, build_skill_agent, run_skill_agent,
        )

        llm = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        lib = SkillLibrary()   # no embeddings — uses LLM selection
        lib.register_many([
            Skill(add,            category="math",  tags=["arithmetic"]),
            Skill(multiply,       category="math",  tags=["arithmetic"]),
            Skill(summarise_text, category="text",  tags=["nlp"]),
            Skill(translate_text, category="text",  tags=["nlp"]),
            Skill(read_file,      category="io",    tags=["filesystem"]),
            Skill(write_file,     category="io",    tags=["filesystem"]),
        ])

        graph = build_skill_agent(llm, lib, top_k=3, strategy="llm")
        result = run_skill_agent(
            graph, lib, "What is 7 multiplied by 8?", thread_id="smoke-skill-math"
        )

        assert result.response != ""
        # Math tools should have been selected
        math_selected = any(
            t in result.selected_tools for t in ("add", "multiply")
        )
        assert math_selected, f"Expected math tools, got: {result.selected_tools}"

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_llm_selection_chooses_text_tools(self):
        """LLM should select text tools for a summarisation query."""
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.skill_library_agent import (
            Skill, SkillLibrary, build_skill_agent, run_skill_agent,
        )

        llm = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        lib = SkillLibrary()
        lib.register_many([
            Skill(add,            category="math"),
            Skill(multiply,       category="math"),
            Skill(summarise_text, category="text", tags=["summarise", "nlp"]),
            Skill(translate_text, category="text", tags=["translate", "nlp"]),
        ])

        graph = build_skill_agent(llm, lib, top_k=2, strategy="llm")
        result = run_skill_agent(
            graph, lib,
            "Summarise this: LangGraph is a framework for building stateful agents.",
            thread_id="smoke-skill-text",
        )

        assert result.response != ""
        text_selected = any(
            t in result.selected_tools for t in ("summarise_text", "translate_text")
        )
        assert text_selected, f"Expected text tools, got: {result.selected_tools}"

    @pytest.mark.smoke
    @skip_no_openai
    def test_semantic_selection_with_openai_embeddings(self):
        """Semantic selection should work with OpenAI embeddings."""
        from langchain_openai import OpenAIEmbeddings
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.skill_library_agent import (
            Skill, SkillLibrary, build_skill_agent, run_skill_agent,
        )

        llm = get_llm("openai", model="gpt-4o-mini")
        lib = SkillLibrary(embeddings=OpenAIEmbeddings())
        lib.register_many([
            Skill(add,            category="math",  tags=["arithmetic", "numbers"]),
            Skill(multiply,       category="math",  tags=["arithmetic", "numbers"]),
            Skill(summarise_text, category="text",  tags=["nlp", "summary"]),
            Skill(read_file,      category="io",    tags=["filesystem", "files"]),
        ])
        lib.build_index()

        graph = build_skill_agent(llm, lib, top_k=2, strategy="semantic")
        result = run_skill_agent(
            graph, lib, "What is 5 + 3?", thread_id="smoke-skill-semantic"
        )

        assert result.response != ""
        # Semantic search should have selected math tools
        assert "add" in result.selected_tools or "multiply" in result.selected_tools


# ── Mock helpers ───────────────────────────────────────────────────────────

def _mock_llm() -> MagicMock:
    """LLM that returns a plain text answer with no tool calls."""
    from agentic_patterns.patterns.skill_library_agent import SkillSelection

    selection = SkillSelection(
        selected_tool_names=["add"],
        reasoning="Math query needs add tool.",
    )
    structured = MagicMock()
    structured.invoke = MagicMock(return_value=selection)

    llm = MagicMock()
    llm.with_structured_output = MagicMock(return_value=structured)
    llm.bind_tools = MagicMock(return_value=MagicMock(
        invoke=MagicMock(return_value=AIMessage(content="Mock answer.", tool_calls=[]))
    ))
    return llm


def _mock_llm_with_selection(lib) -> MagicMock:
    """LLM that selects the first registered skill and gives a plain answer."""
    from agentic_patterns.patterns.skill_library_agent import SkillSelection

    first_tool = lib.all_skills[0].name if lib.all_skills else "add"
    selection = SkillSelection(
        selected_tool_names=[first_tool],
        reasoning="Test selection.",
    )
    structured = MagicMock()
    structured.invoke = MagicMock(return_value=selection)

    llm = MagicMock()
    llm.with_structured_output = MagicMock(return_value=structured)
    llm.bind_tools = MagicMock(return_value=MagicMock(
        invoke=MagicMock(return_value=AIMessage(content="Test response.", tool_calls=[]))
    ))
    return llm


def _fake_embeddings():
    """
    Deterministic fake embeddings for unit tests.
    Returns fixed-dimension vectors without any API calls.

    Note: langchain_core.embeddings.FakeEmbeddings has a bug where it
    references `np` without importing numpy, so we use a custom implementation.
    """
    import random
    from langchain_core.embeddings import Embeddings

    class SimpleFakeEmbeddings(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [self.embed_query(t) for t in texts]

        def embed_query(self, text: str) -> list[float]:
            # Use text hash for deterministic but varied embeddings
            random.seed(hash(text) % 100000)
            return [random.random() for _ in range(64)]

    return SimpleFakeEmbeddings()