"""
tests/test_mcp_agent.py
========================
Tests for src/agentic_patterns/patterns/mcp_agent.py

TEST LAYERS
-----------
  Unit tests  — dataclasses, system prompt builder, out-of-scope detection,
                tool metadata, bundle.describe_tools() — no MCP server needed
  Smoke tests — real MCP server connections (skipped if server not available)

KEY TESTING APPROACH
---------------------
MCP server connections are async and require external processes.
Unit tests mock the tool loading step so the graph structure and routing
logic can be verified without a running MCP server.

VERSIONS TESTED
---------------
  langchain-mcp-adapters >= 0.1.0
  langgraph               >= 0.3.0
  langchain-core          >= 0.3.0
  pytest                  >= 9.0.0
"""

import os
from unittest.mock import AsyncMock, MagicMock, patch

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


def _mcp_filesystem_available() -> bool:
    """Check if npx is available for running @modelcontextprotocol/server-filesystem."""
    import shutil
    return shutil.which("npx") is not None


skip_no_anthropic = pytest.mark.skipif(
    not _has_env("ANTHROPIC_API_KEY"),
    reason="ANTHROPIC_API_KEY not set",
)
skip_no_ollama = pytest.mark.skipif(
    not _ollama_reachable(),
    reason="Ollama not reachable at localhost:11434",
)
skip_no_mcp_filesystem = pytest.mark.skipif(
    not _mcp_filesystem_available(),
    reason="npx not available — cannot launch @modelcontextprotocol/server-filesystem",
)


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — dataclasses and metadata
# ══════════════════════════════════════════════════════════════════════════

class TestDataclasses:

    @pytest.mark.unit
    def test_tool_info_fields(self):
        from agentic_patterns.patterns.mcp_agent import ToolInfo

        t = ToolInfo(name="read_file", description="Read a file", server="filesystem")
        assert t.name == "read_file"
        assert t.server == "filesystem"

    @pytest.mark.unit
    def test_resource_info_fields(self):
        from agentic_patterns.patterns.mcp_agent import ResourceInfo

        r = ResourceInfo(
            uri="file:///tmp/test.txt",
            name="test.txt",
            description="A test file",
            server="filesystem",
        )
        assert r.uri == "file:///tmp/test.txt"

    @pytest.mark.unit
    def test_mcp_agent_result_defaults(self):
        from agentic_patterns.patterns.mcp_agent import McpAgentResult

        result = McpAgentResult(user_input="hello", response="world")
        assert result.tools_used == []
        assert result.out_of_scope is False
        assert result.suggestion == ""

    @pytest.mark.unit
    def test_mcp_agent_bundle_describe_tools_empty(self):
        from agentic_patterns.patterns.mcp_agent import McpAgentBundle

        bundle = McpAgentBundle(
            graph=MagicMock(),
            tools=[],
            tool_infos=[],
            server_names=[],
        )
        desc = bundle.describe_tools()
        assert "No tools available" in desc

    @pytest.mark.unit
    def test_mcp_agent_bundle_describe_tools_populated(self):
        from agentic_patterns.patterns.mcp_agent import McpAgentBundle, ToolInfo

        bundle = McpAgentBundle(
            graph=MagicMock(),
            tools=[],
            tool_infos=[
                ToolInfo("read_file", "Read a file from disk.", "filesystem"),
                ToolInfo("write_file", "Write content to a file.", "filesystem"),
            ],
            server_names=["filesystem"],
        )
        desc = bundle.describe_tools()
        assert "read_file" in desc
        assert "write_file" in desc
        assert "[filesystem]" in desc
        assert "2 total" in desc


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — system prompt builder
# ══════════════════════════════════════════════════════════════════════════

class TestSystemPromptBuilder:

    @pytest.mark.unit
    def test_prompt_contains_tool_names(self):
        from agentic_patterns.patterns.mcp_agent import ToolInfo, _build_system_prompt

        tool_infos = [
            ToolInfo("read_file",  "Read a file.", "filesystem"),
            ToolInfo("write_file", "Write a file.", "filesystem"),
        ]
        prompt = _build_system_prompt(tool_infos)
        assert "read_file" in prompt
        assert "write_file" in prompt

    @pytest.mark.unit
    def test_prompt_contains_out_of_scope_instruction(self):
        from agentic_patterns.patterns.mcp_agent import _build_system_prompt

        prompt = _build_system_prompt([])
        assert "OUT_OF_SCOPE:" in prompt
        assert "NEEDS:" in prompt

    @pytest.mark.unit
    def test_prompt_with_no_tools_says_none(self):
        from agentic_patterns.patterns.mcp_agent import _build_system_prompt

        prompt = _build_system_prompt([])
        assert "none" in prompt.lower()


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — out-of-scope response builder
# ══════════════════════════════════════════════════════════════════════════

class TestOutOfScopeResponse:

    @pytest.mark.unit
    def test_out_of_scope_response_contains_reason(self):
        from agentic_patterns.patterns.mcp_agent import (
            McpAgentBundle, ToolInfo, _build_out_of_scope_response,
        )

        bundle = McpAgentBundle(
            graph=MagicMock(), tools=[],
            tool_infos=[ToolInfo("read_file", "Read file", "filesystem")],
            server_names=["filesystem"],
        )
        raw = "OUT_OF_SCOPE: No email tools | NEEDS: An email MCP server"
        response = _build_out_of_scope_response(raw, bundle)

        assert "No email tools" in response
        assert "email" in response.lower()

    @pytest.mark.unit
    def test_out_of_scope_response_shows_connected_servers(self):
        from agentic_patterns.patterns.mcp_agent import (
            McpAgentBundle, _build_out_of_scope_response,
        )

        bundle = McpAgentBundle(
            graph=MagicMock(), tools=[], tool_infos=[],
            server_names=["filesystem", "github"],
        )
        raw = "OUT_OF_SCOPE: No weather tools | NEEDS: weather server"
        response = _build_out_of_scope_response(raw, bundle)

        assert "filesystem" in response
        assert "github" in response

    @pytest.mark.unit
    def test_out_of_scope_response_includes_how_to_add(self):
        from agentic_patterns.patterns.mcp_agent import (
            McpAgentBundle, _build_out_of_scope_response,
        )

        bundle = McpAgentBundle(
            graph=MagicMock(), tools=[], tool_infos=[], server_names=[],
        )
        response = _build_out_of_scope_response("OUT_OF_SCOPE: missing", bundle)

        assert "server_configs" in response
        assert "build_mcp_agent" in response

    @pytest.mark.unit
    def test_known_domain_triggers_specific_suggestion(self):
        """Email domain should trigger mcp-server-gmail suggestion."""
        from agentic_patterns.patterns.mcp_agent import (
            McpAgentBundle, _build_out_of_scope_response,
        )

        bundle = McpAgentBundle(
            graph=MagicMock(), tools=[], tool_infos=[], server_names=[],
        )
        raw = "OUT_OF_SCOPE: No email | NEEDS: email server"
        response = _build_out_of_scope_response(raw, bundle)

        assert "gmail" in response.lower() or "outlook" in response.lower()


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — build_mcp_agent with mocked tool loading
# ══════════════════════════════════════════════════════════════════════════

class TestBuildMcpAgent:

    @pytest.mark.unit
    def test_graph_compiles_with_mocked_tools(self):
        """
        build_mcp_agent compiles a graph when tool loading is mocked.
        Tests the graph assembly logic without a real MCP server.
        """
        from agentic_patterns.patterns.mcp_agent import (
            ToolInfo, build_mcp_agent,
        )

        mock_tools  = [_mock_tool("read_file"), _mock_tool("write_file")]
        mock_infos  = [ToolInfo("read_file", "Read", "fs"), ToolInfo("write_file", "Write", "fs")]
        mock_names  = ["fs"]

        with patch(
            "agentic_patterns.patterns.mcp_agent.asyncio.run",
            return_value=(mock_tools, mock_infos, mock_names),
        ):
            bundle = build_mcp_agent(_mock_llm(), server_configs={"fs": {}})

        assert bundle is not None
        assert bundle.graph is not None
        assert len(bundle.tools) == 2
        assert len(bundle.tool_infos) == 2
        assert bundle.server_names == ["fs"]

    @pytest.mark.unit
    def test_graph_has_agent_and_tools_nodes(self):
        from agentic_patterns.patterns.mcp_agent import build_mcp_agent

        with patch(
            "agentic_patterns.patterns.mcp_agent.asyncio.run",
            return_value=([], [], []),
        ):
            bundle = build_mcp_agent(_mock_llm(), server_configs={})

        nodes = set(bundle.graph.get_graph().nodes.keys())
        assert "agent" in nodes
        assert "tools" in nodes

    @pytest.mark.unit
    def test_custom_system_prompt_accepted(self):
        from agentic_patterns.patterns.mcp_agent import build_mcp_agent

        with patch(
            "agentic_patterns.patterns.mcp_agent.asyncio.run",
            return_value=([], [], []),
        ):
            bundle = build_mcp_agent(
                _mock_llm(),
                server_configs={},
                system_prompt="Custom prompt.",
            )
        assert bundle is not None


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS — run_mcp_agent with mocked graph
# ══════════════════════════════════════════════════════════════════════════

class TestRunMcpAgent:

    @pytest.mark.unit
    def test_returns_mcp_agent_result(self):
        from agentic_patterns.patterns.mcp_agent import (
            McpAgentBundle, McpAgentResult, run_mcp_agent,
        )

        bundle = _mock_bundle_with_response("Here is the file content.")
        result = run_mcp_agent(bundle, "Read test.txt", thread_id="t-result")

        assert isinstance(result, McpAgentResult)
        assert result.user_input == "Read test.txt"
        assert result.response == "Here is the file content."
        assert result.out_of_scope is False

    @pytest.mark.unit
    def test_detects_out_of_scope_response(self):
        from agentic_patterns.patterns.mcp_agent import (
            McpAgentBundle, run_mcp_agent,
        )

        bundle = _mock_bundle_with_response(
            "OUT_OF_SCOPE: No email tools | NEEDS: An email MCP server"
        )
        result = run_mcp_agent(bundle, "Send an email to JT", thread_id="t-oos")

        assert result.out_of_scope is True
        assert "server_configs" in result.response   # includes how-to-add instructions

    @pytest.mark.unit
    def test_out_of_scope_response_is_not_raw_prefix(self):
        """
        The final response should be the formatted suggestion, not the raw
        OUT_OF_SCOPE: string.
        """
        from agentic_patterns.patterns.mcp_agent import run_mcp_agent

        bundle = _mock_bundle_with_response(
            "OUT_OF_SCOPE: No search tools | NEEDS: A search MCP server"
        )
        result = run_mcp_agent(bundle, "Search the web", thread_id="t-fmt")

        assert not result.response.startswith("OUT_OF_SCOPE:")
        assert "out of scope" in result.response.lower()


# ══════════════════════════════════════════════════════════════════════════
# SMOKE TESTS — real MCP server (filesystem)
# ══════════════════════════════════════════════════════════════════════════

class TestMcpFilesystemSmoke:
    """
    Integration tests using @modelcontextprotocol/server-filesystem (local stdio).
    Requires: npx installed (npm/Node.js)
    The server is launched as a subprocess by the MCP client.
    """

    @pytest.mark.smoke
    @skip_no_anthropic
    @skip_no_mcp_filesystem
    def test_filesystem_tools_are_discovered(self, tmp_path):
        """build_mcp_agent should discover tools from the filesystem server."""
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.mcp_agent import build_mcp_agent

        llm = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        bundle = build_mcp_agent(
            llm,
            server_configs={
                "filesystem": {
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-filesystem", str(tmp_path)],
                    "transport": "stdio",
                }
            },
        )

        assert len(bundle.tools) > 0
        tool_names = [t.name for t in bundle.tool_infos]
        assert any("file" in n.lower() or "read" in n.lower() or "list" in n.lower()
                   for n in tool_names)

    @pytest.mark.smoke
    @skip_no_anthropic
    @skip_no_mcp_filesystem
    def test_agent_reads_file_via_mcp(self, tmp_path):
        """Agent should be able to read a file using the filesystem MCP server."""
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.mcp_agent import build_mcp_agent, run_mcp_agent

        # Create a test file
        test_file = tmp_path / "hello.txt"
        test_file.write_text("Hello from MCP filesystem test!")

        llm = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        bundle = build_mcp_agent(
            llm,
            server_configs={
                "filesystem": {
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-filesystem", str(tmp_path)],
                    "transport": "stdio",
                }
            },
        )
        result = run_mcp_agent(
            bundle,
            f"Read the file hello.txt and tell me what it says.",
            thread_id="smoke-mcp-read",
        )

        assert result.out_of_scope is False
        assert "Hello from MCP" in result.response or len(result.tools_used) > 0

    @pytest.mark.smoke
    @skip_no_anthropic
    @skip_no_mcp_filesystem
    def test_out_of_scope_for_email_question(self, tmp_path):
        """Email question should be out-of-scope when only filesystem is connected."""
        from agentic_patterns.core.llm import get_llm
        from agentic_patterns.patterns.mcp_agent import build_mcp_agent, run_mcp_agent

        llm = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        bundle = build_mcp_agent(
            llm,
            server_configs={
                "filesystem": {
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-filesystem", str(tmp_path)],
                    "transport": "stdio",
                }
            },
        )
        result = run_mcp_agent(
            bundle,
            "Send an email to jt@example.com saying hello.",
            thread_id="smoke-mcp-oos",
        )

        assert result.out_of_scope is True
        assert "server_configs" in result.response


# ── Mock helpers ───────────────────────────────────────────────────────────

def _make_test_tool(name: str, description: str, server: str = "mock_server"):
    """
    Create a real tool object for testing.

    ToolNode requires actual tool objects with __name__ and callable behavior,
    not MagicMock objects. This helper creates real @tool decorated functions.
    """
    from langchain_core.tools import tool as tool_decorator

    @tool_decorator
    def test_tool_fn(input_str: str) -> str:
        """A test tool function."""
        return f"mock result from {name}"

    # Override the auto-generated name and description
    test_tool_fn.name = name
    test_tool_fn.description = description
    # Add metadata to match MCP tool structure
    test_tool_fn.metadata = {"server": server}

    return test_tool_fn


def _mock_tool(name: str):
    """Create a real tool object with a given name for testing."""
    return _make_test_tool(name, f"A mock tool: {name}", "mock_server")


def _mock_llm() -> MagicMock:
    """LLM mock that returns a plain text response with no tool calls."""
    llm = MagicMock()
    llm.bind_tools = MagicMock(return_value=MagicMock(
        invoke=MagicMock(return_value=AIMessage(content="Mock response.", tool_calls=[]))
    ))
    return llm


def _mock_bundle_with_response(response_text: str):
    """
    Create a McpAgentBundle whose graph.ainvoke returns a controlled response.
    Used to test run_mcp_agent() without a real graph or MCP server.
    """
    from agentic_patterns.patterns.mcp_agent import McpAgentBundle, ToolInfo

    mock_graph = MagicMock()
    mock_graph.ainvoke = AsyncMock(return_value={
        "messages": [
            HumanMessage(content="test input"),
            AIMessage(content=response_text, tool_calls=[]),
        ]
    })
    mock_graph.get_graph = MagicMock(return_value=MagicMock(nodes={}))

    return McpAgentBundle(
        graph=mock_graph,
        tools=[],
        tool_infos=[
            ToolInfo("read_file", "Read a file", "filesystem"),
        ],
        server_names=["filesystem"],
    )