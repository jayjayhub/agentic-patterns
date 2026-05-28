"""
src/agentic_patterns/patterns/mcp_agent.py
==========================================
Pattern 7: MCP Agent (Model Context Protocol)

VERSIONS USED
-------------
  langchain-mcp-adapters >= 0.1.0
  langgraph               >= 0.3.0
  langchain-core          >= 0.3.0
  pydantic                >= 2.0.0
  Python                  >= 3.11

WHAT IS THE MCP AGENT PATTERN?
--------------------------------
An agent that dynamically discovers tools and resources from one or more
MCP servers at startup, then uses them to answer user questions.

Unlike other patterns where tools are hardcoded in Python, this agent:
  1. Connects to MCP servers (local subprocess or remote HTTP/SSE)
  2. Discovers available tools and resources at runtime
  3. Presents a summary of what it can do
  4. Answers questions using those tools via a ReAct loop
  5. If a question cannot be answered with available tools, returns a
     structured "out of scope" response explaining what MCP server
     would be needed to answer it

This makes the agent self-describing and composable — adding a new MCP
server automatically expands what the agent can do.

MCP TRANSPORT TYPES
--------------------
  stdio — local subprocess (Claude Desktop / development use case)
    {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
      "transport": "stdio"
    }

  http  — remote server over HTTP (production, Claude.ai connectors)
    {
      "url": "https://mcp.example.com/mcp",
      "transport": "http"
    }

  sse   — Server-Sent Events (older remote transport, still widely used)
    {
      "url": "http://localhost:8000/sse",
      "transport": "sse"
    }

WHY ASYNC?
-----------
`MultiServerMCPClient.get_tools()` is a coroutine — MCP connections are
inherently async (subprocess I/O or HTTP streams). This pattern uses
`asyncio.run()` internally so callers can use the synchronous public API
(`build_mcp_agent`, `run_mcp_agent`) without managing event loops.

GRAPH STRUCTURE
---------------
  Same ReAct loop as react_agent.py, but tools come from MCP servers
  rather than hardcoded @tool functions:

  [START]
     |
  [agent]  <────────────────┐
     |                      │
  tool calls?               │
  YES → [tools] ────────────┘   (MCP tools via ToolNode)
  NO  → [END]

OUT-OF-SCOPE DETECTION
-----------------------
The agent's system prompt instructs it to respond with a structured
"OUT_OF_SCOPE:" prefix when a question cannot be answered with available
tools. The runner detects this prefix and returns a rich suggestion
response explaining what MCP server would help.

PUBLIC API
----------
  McpServerConfig        — TypedDict for server connection config
  build_mcp_agent(llm, server_configs, system_prompt) -> McpAgentBundle
  run_mcp_agent(bundle, user_input, thread_id)        -> McpAgentResult
  McpAgentBundle         — holds compiled graph + tool metadata
  McpAgentResult         — result with response, tools used, out_of_scope flag
"""

import asyncio
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel
from typing_extensions import Annotated, TypedDict


# ---------------------------------------------------------------------------
# MCP server config type
# ---------------------------------------------------------------------------

class McpServerConfig(TypedDict, total=False):
    """
    Configuration for a single MCP server connection.

    For stdio (local subprocess):
        {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
            "transport": "stdio"
        }

    For http (remote):
        {
            "url": "https://mcp.example.com/mcp",
            "transport": "http"
        }

    For sse (remote legacy):
        {
            "url": "http://localhost:8000/sse",
            "transport": "sse"
        }
    """
    transport: str          # "stdio" | "http" | "sse"
    command:   str          # stdio only: executable name
    args:      list[str]    # stdio only: arguments
    url:       str          # http/sse only: server URL
    env:       dict         # stdio only: environment variables
    headers:   dict         # http/sse only: request headers


# ---------------------------------------------------------------------------
# Tool metadata
# ---------------------------------------------------------------------------

@dataclass
class ToolInfo:
    """Metadata about a single discovered MCP tool."""
    name:        str
    description: str
    server:      str   # which MCP server provided this tool


@dataclass
class ResourceInfo:
    """Metadata about a single discovered MCP resource."""
    uri:         str
    name:        str
    description: str
    server:      str


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class McpAgentResult:
    """
    Final output of the MCP agent.

    Attributes:
        user_input:    The original user question.
        response:      The agent's answer (or out-of-scope message).
        tools_used:    Names of MCP tools actually invoked during the run.
        out_of_scope:  True if the question could not be answered with
                       available tools.
        suggestion:    If out_of_scope, a suggestion for which MCP server
                       would enable answering this question.
    """
    user_input:   str
    response:     str
    tools_used:   list[str] = field(default_factory=list)
    out_of_scope: bool = False
    suggestion:   str = ""


# ---------------------------------------------------------------------------
# MCP Agent Bundle
# ---------------------------------------------------------------------------

@dataclass
class McpAgentBundle:
    """
    Holds everything built by build_mcp_agent().

    Attributes:
        graph:      The compiled LangGraph StateGraph (ReAct loop).
        tools:      List of discovered MCP tools as BaseTool objects.
        tool_infos: Human-readable metadata for each tool.
        server_names: Names of connected MCP servers.
    """
    graph:        CompiledStateGraph
    tools:        list[BaseTool]
    tool_infos:   list[ToolInfo]
    server_names: list[str]

    def describe_tools(self) -> str:
        """
        Return a formatted summary of all available tools.
        Useful for displaying to the user before they ask a question.
        """
        if not self.tool_infos:
            return "No tools available. No MCP servers are connected."

        lines = [f"Available tools ({len(self.tool_infos)} total):"]
        by_server: dict[str, list[ToolInfo]] = {}
        for t in self.tool_infos:
            by_server.setdefault(t.server, []).append(t)

        for server, tools in by_server.items():
            lines.append(f"\n  [{server}]")
            for tool in tools:
                desc = tool.description[:80] + "..." if len(tool.description) > 80 else tool.description
                lines.append(f"    • {tool.name}: {desc}")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

class McpAgentState(TypedDict):
    """State for the MCP ReAct agent loop."""
    messages: Annotated[list, add_messages]


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------

def _build_system_prompt(tool_infos: list[ToolInfo]) -> str:
    """
    Build the agent system prompt with a live list of available tools.

    The prompt instructs the agent to:
      - Use available tools to answer questions
      - Respond with OUT_OF_SCOPE: prefix when it cannot answer
    """
    tool_summary = "\n".join(
        f"  - {t.name} ({t.server}): {t.description[:100]}"
        for t in tool_infos
    ) or "  (none — no MCP servers connected)"

    return f"""
You are a helpful assistant with access to tools from connected MCP servers.

AVAILABLE TOOLS:
{tool_summary}

INSTRUCTIONS:
1. Use the available tools to answer the user's question as completely as possible.
2. If you need to call multiple tools, do so — work through the problem step by step.
3. If the question CANNOT be answered with the available tools (wrong domain, missing
   server, or capability not present), respond with EXACTLY this format:
   OUT_OF_SCOPE: <brief reason why> | NEEDS: <what type of MCP server would help>

   Examples of OUT_OF_SCOPE responses:
   OUT_OF_SCOPE: No email tools available | NEEDS: An email MCP server (e.g. mcp-server-gmail)
   OUT_OF_SCOPE: No database access | NEEDS: A database MCP server (e.g. mcp-server-postgres)
   OUT_OF_SCOPE: No web search capability | NEEDS: A search MCP server (e.g. mcp-server-brave-search)

4. Never make up information. If tools return errors, report them honestly.
5. Keep responses concise and focused on what the user asked.
""".strip()


# ---------------------------------------------------------------------------
# Async internals
# ---------------------------------------------------------------------------

async def _async_load_tools(
    server_configs: dict[str, McpServerConfig],
) -> tuple[list[BaseTool], list[ToolInfo], list[str]]:
    """
    Connect to all MCP servers and load their tools asynchronously.

    Returns:
        (tools, tool_infos, server_names)
    """
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError as e:
        raise ImportError(
            "langchain-mcp-adapters is not installed.\n"
            "Run: uv add langchain-mcp-adapters"
        ) from e

    # As of langchain-mcp-adapters 0.1.0, MultiServerMCPClient is no longer
    # a context manager — just instantiate and call get_tools() directly
    client = MultiServerMCPClient(server_configs)  # type: ignore[arg-type]
    tools: list[BaseTool] = await client.get_tools()

    tool_infos: list[ToolInfo] = []
    for tool in tools:
        # langchain-mcp-adapters tags each tool with its source server
        # in tool.metadata["server"] — fall back to "unknown" if absent
        server = (
            getattr(tool, "metadata", {}).get("server", "unknown")
            if hasattr(tool, "metadata") else "unknown"
        )
        tool_infos.append(ToolInfo(
            name=tool.name,
            description=tool.description or "",
            server=server,
        ))

    server_names = list(server_configs.keys())
    return tools, tool_infos, server_names


async def _async_invoke_agent(
    graph: CompiledStateGraph,
    user_input: str,
    config: RunnableConfig,
) -> dict:
    """Invoke the compiled graph asynchronously."""
    from langchain_core.messages import HumanMessage

    inputs = {"messages": [HumanMessage(content=user_input)]}
    return await graph.ainvoke(inputs, config=config)


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_mcp_agent(
    llm: BaseChatModel,
    server_configs: dict[str, McpServerConfig],
    system_prompt: str | None = None,
) -> McpAgentBundle:
    """
    Connect to MCP servers, discover tools, and compile a ReAct agent.

    This function is synchronous — it runs the async tool discovery
    internally using asyncio.run(). Call it once at startup.

    Args:
        llm:            Any LangChain BaseChatModel from get_llm().
                        Must support tool calling (bind_tools).
        server_configs: Dict of server_name -> McpServerConfig.
                        Supports stdio (local) and http/sse (remote).
        system_prompt:  Override the auto-generated system prompt.
                        If None, a prompt is built from discovered tools.

    Returns:
        McpAgentBundle with the compiled graph and tool metadata.

    Raises:
        ImportError: If langchain-mcp-adapters is not installed.
        Exception:   If any MCP server fails to connect.

    Example:
        bundle = build_mcp_agent(
            llm=get_llm("anthropic"),
            server_configs={
                "filesystem": {
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
                    "transport": "stdio",
                },
            },
        )
    """
    # Load tools synchronously (wraps async internally)
    tools, tool_infos, server_names = asyncio.run(
        _async_load_tools(server_configs)
    )

    # Build system prompt from discovered tools if not provided
    resolved_prompt = system_prompt or _build_system_prompt(tool_infos)

    # Bind tools to LLM
    llm_with_tools = llm.bind_tools(tools)
    tool_node = ToolNode(tools)

    # ── Node: agent ───────────────────────────────────────────────────────
    def agent_node(state: McpAgentState) -> dict:
        """Call the LLM with system prompt + conversation history."""
        messages = [SystemMessage(content=resolved_prompt)] + state["messages"]
        response: AIMessage = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    # ── Routing ───────────────────────────────────────────────────────────
    def should_continue(state: McpAgentState) -> str:
        """Route to tools if tool_calls present, else END."""
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "__end__"

    # ── Assemble graph ────────────────────────────────────────────────────
    graph = StateGraph(McpAgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "__end__": END},
    )
    graph.add_edge("tools", "agent")

    compiled = graph.compile(checkpointer=MemorySaver())

    return McpAgentBundle(
        graph=compiled,
        tools=tools,
        tool_infos=tool_infos,
        server_names=server_names,
    )


# ---------------------------------------------------------------------------
# Runner helper
# ---------------------------------------------------------------------------

_OUT_OF_SCOPE_PREFIX = "OUT_OF_SCOPE:"

_MCP_SERVER_SUGGESTIONS: dict[str, str] = {
    "email":      "mcp-server-gmail or mcp-server-outlook  (uv add mcp-server-gmail)",
    "file":       "@modelcontextprotocol/server-filesystem  (npx -y @modelcontextprotocol/server-filesystem /path)",
    "database":   "mcp-server-postgres or mcp-server-sqlite  (uv add mcp-server-postgres)",
    "search":     "mcp-server-brave-search  (uv add mcp-server-brave-search)",
    "calendar":   "mcp-server-google-calendar  (uv add mcp-server-google-calendar)",
    "github":     "@modelcontextprotocol/server-github  (npx -y @modelcontextprotocol/server-github)",
    "slack":      "mcp-server-slack  (uv add mcp-server-slack)",
    "weather":    "mcp-server-weather  (uv add mcp-server-openweather)",
}


def _build_out_of_scope_response(raw_response: str, bundle: McpAgentBundle) -> str:
    """
    Build a rich out-of-scope response with actionable suggestions.

    Parses the agent's OUT_OF_SCOPE: response and adds:
      - What servers are currently connected
      - A specific MCP server suggestion if the domain is recognised
      - Generic instructions for adding any MCP server
    """
    # Parse: "OUT_OF_SCOPE: <reason> | NEEDS: <what>"
    reason = raw_response.replace(_OUT_OF_SCOPE_PREFIX, "").strip()
    needs  = ""
    if "| NEEDS:" in reason:
        parts  = reason.split("| NEEDS:", 1)
        reason = parts[0].strip()
        needs  = parts[1].strip()

    # Try to match a known domain from the NEEDS text
    suggestion_detail = ""
    needs_lower = needs.lower()
    for keyword, server_hint in _MCP_SERVER_SUGGESTIONS.items():
        if keyword in needs_lower:
            suggestion_detail = f"\n  Suggested server: {server_hint}"
            break

    connected = (
        ", ".join(bundle.server_names)
        if bundle.server_names else "none"
    )
    available_tools = (
        ", ".join(t.name for t in bundle.tool_infos[:6])
        + ("..." if len(bundle.tool_infos) > 6 else "")
        if bundle.tool_infos else "none"
    )

    return (
        f"I don't have the tools and resources to answer this question "
        f"because it is out of scope.\n\n"
        f"Reason: {reason}\n\n"
        f"Currently connected MCP servers: {connected}\n"
        f"Available tools: {available_tools}\n"
        + (f"\nTo answer this question you would need: {needs}{suggestion_detail}\n" if needs else "")
        + "\nHow to add an MCP server:\n"
        "  1. Find a server: https://github.com/modelcontextprotocol/servers\n"
        "  2. Add it to your server_configs dict:\n"
        "       server_configs={\n"
        '         "my_server": {\n'
        '           "command": "uvx",\n'
        '           "args": ["mcp-server-name"],\n'
        '           "transport": "stdio",\n'
        "         }\n"
        "       }\n"
        "  3. Rebuild the agent: bundle = build_mcp_agent(llm, server_configs)"
    )


def run_mcp_agent(
    bundle: McpAgentBundle,
    user_input: str,
    thread_id: str = "default",
) -> McpAgentResult:
    """
    Run the MCP agent for a single user question.

    Handles the async graph invocation synchronously via asyncio.run().

    Args:
        bundle:     McpAgentBundle from build_mcp_agent().
        user_input: The user's question.
        thread_id:  Conversation thread for MemorySaver checkpointing.

    Returns:
        McpAgentResult with response, tools used, and out-of-scope metadata.
    """
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    result = asyncio.run(
        _async_invoke_agent(bundle.graph, user_input, config)
    )

    messages = result.get("messages", [])

    # Find the final AI response
    final_ai = next(
        (m for m in reversed(messages) if isinstance(m, AIMessage)),
        None,
    )
    # AIMessage.content can be str | list — ensure we always have a string
    raw_content = final_ai.content if final_ai else ""
    response_text = raw_content if isinstance(raw_content, str) else str(raw_content)

    # Collect tool names from ToolMessages in the conversation
    from langchain_core.messages import ToolMessage
    tools_used = [
        m.name for m in messages
        if isinstance(m, ToolMessage) and hasattr(m, "name") and m.name
    ]
    # Also collect from AIMessage tool_calls (covers the call even if result not yet visible)
    for m in messages:
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                name = tc.get("name", "")
                if name and name not in tools_used:
                    tools_used.append(name)

    # Detect out-of-scope response
    out_of_scope = response_text.strip().startswith(_OUT_OF_SCOPE_PREFIX)
    suggestion   = ""
    if out_of_scope:
        suggestion    = _build_out_of_scope_response(response_text, bundle)
        response_text = suggestion

    return McpAgentResult(
        user_input=user_input,
        response=response_text,
        tools_used=tools_used,
        out_of_scope=out_of_scope,
        suggestion=suggestion,
    )