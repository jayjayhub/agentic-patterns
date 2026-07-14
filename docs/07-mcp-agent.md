# Pattern 7: MCP Agent (Model Context Protocol)

## Versions

| Package | Version |
|---------|---------|
| `langchain-mcp-adapters` | >= 0.1.0 |
| `langgraph` | >= 0.3.0 |
| `langchain-core` | >= 0.3.0 |
| Python | >= 3.11 |

> Install: `uv add langchain-mcp-adapters`

---

## What Is the MCP Agent Pattern?

An agent that **discovers tools and resources from MCP servers at runtime**,
then uses them to answer questions via a ReAct loop.

Unlike other patterns where tools are hardcoded in Python, this agent:

1. Connects to one or more MCP servers at startup
2. Calls `get_tools()` to discover available tools dynamically
3. Presents a summary of what it can do (`bundle.describe_tools()`)
4. Answers questions using those tools
5. If a question cannot be answered, returns a structured out-of-scope
   response explaining **which MCP server would enable it**

This makes the agent self-describing and composable — adding a new MCP
server automatically expands what it can do with no code changes.

---

## MCP Transport Types

| Transport | When to use | Config key |
|-----------|------------|------------|
| `stdio` | Local subprocess (development, Claude Desktop) | `command`, `args` |
| `http` | Remote server over HTTP (production) | `url` |
| `sse` | Remote server over SSE (legacy remote) | `url` |

```python
server_configs = {
    # Local filesystem server (stdio)
    "filesystem": {
        "command":   "npx",
        "args":      ["-y", "@modelcontextprotocol/server-filesystem", "/path/to/dir"],
        "transport": "stdio",
    },
    # Remote server (http)
    "my_api": {
        "url":       "https://mcp.example.com/mcp",
        "transport": "http",
    },
    # Remote server (sse)
    "local_dev": {
        "url":       "http://localhost:8000/sse",
        "transport": "sse",
    },
}
```

---

## Why Async?

`MultiServerMCPClient.get_tools()` is a coroutine — MCP connections are
inherently async (subprocess I/O or HTTP streams). This pattern wraps
the async calls with `asyncio.run()` so the public API (`build_mcp_agent`,
`run_mcp_agent`) is fully synchronous — no `await` needed by callers.

---

## Graph Structure

Same ReAct loop as Pattern 1, but tools come from MCP servers:

```
[START]
   |
[agent]  ←─────────────────────────┐
   |                                │
tool calls? YES → [tools(MCP)] ────┘
            NO  → [END]
```

---

## Out-of-Scope Detection

The system prompt instructs the agent to respond with a structured prefix
when a question cannot be answered with available tools:

```
OUT_OF_SCOPE: No email tools available | NEEDS: An email MCP server
```

The runner detects this prefix and replaces it with a rich response:

```
I don't have the tools and resources to answer this question
because it is out of scope.

Reason: No email tools available

Currently connected MCP servers: filesystem
Available tools: read_file, write_file, list_directory

To answer this question you would need: An email MCP server
  Suggested server: mcp-server-gmail or mcp-server-outlook
    (uv add mcp-server-gmail)

How to add an MCP server:
  1. Find a server: https://github.com/modelcontextprotocol/servers
  2. Add it to your server_configs dict: ...
  3. Rebuild the agent: bundle = build_mcp_agent(llm, server_configs)
```

---

## Implementation

**File:** `src/agentic_patterns/patterns/mcp_agent.py`

### Public API

```python
build_mcp_agent(llm, server_configs, system_prompt) -> McpAgentBundle
run_mcp_agent(bundle, user_input, thread_id)         -> McpAgentResult
```

### McpAgentBundle

```python
@dataclass
class McpAgentBundle:
    graph:        CompiledStateGraph   # compiled ReAct graph
    tools:        list[BaseTool]       # discovered MCP tools
    tool_infos:   list[ToolInfo]       # human-readable metadata
    server_names: list[str]            # connected server names

    def describe_tools(self) -> str:   # formatted tool summary
```

### McpAgentResult

```python
@dataclass
class McpAgentResult:
    user_input:   str
    response:     str          # agent's answer or out-of-scope message
    tools_used:   list[str]    # MCP tool names actually called
    out_of_scope: bool         # True if question not answerable
    suggestion:   str          # how-to-add instructions when out_of_scope
```

---

## How to Use This Pattern

### Step 1 — Install the adapter

```bash
uv add langchain-mcp-adapters
```

### Step 2 — Build the agent

```python
from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.mcp_agent import build_mcp_agent

llm    = get_llm("anthropic")
bundle = build_mcp_agent(
    llm,
    server_configs={
        "filesystem": {
            "command":   "npx",
            "args":      ["-y", "@modelcontextprotocol/server-filesystem", "/tmp/myfiles"],
            "transport": "stdio",
        }
    },
)

# See what tools are available
print(bundle.describe_tools())
```

### Step 3 — Ask questions

```python
from agentic_patterns.patterns.mcp_agent import run_mcp_agent

result = run_mcp_agent(bundle, "List all files and summarise each one.")
print(result.response)
print(f"Tools used: {result.tools_used}")

# Ask something out of scope
result = run_mcp_agent(bundle, "Send an email to jt@example.com")
if result.out_of_scope:
    print(result.suggestion)   # includes how to add the right MCP server
```

### Step 4 — Add multiple servers

```python
bundle = build_mcp_agent(
    llm,
    server_configs={
        "filesystem": {
            "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
            "transport": "stdio",
        },
        "github": {
            "command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"],
            "transport": "stdio",
            "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "your-token"},
        },
    },
)
```

### Step 5 — Connect to a remote server

```python
bundle = build_mcp_agent(
    llm,
    server_configs={
        "my_api": {
            "url":       "https://mcp.mycompany.com/mcp",
            "transport": "http",
            "headers":   {"Authorization": "Bearer my-token"},
        }
    },
)
```

---

## Popular MCP Servers

| Server | What it provides | Install |
|--------|-----------------|---------|
| `@modelcontextprotocol/server-filesystem` | Read/write local files | `npx -y @modelcontextprotocol/server-filesystem /path` |
| `@modelcontextprotocol/server-github` | GitHub repos, issues, PRs | `npx -y @modelcontextprotocol/server-github` |
| `mcp-server-postgres` | PostgreSQL queries | `uv add mcp-server-postgres` |
| `mcp-server-brave-search` | Web search | `uv add mcp-server-brave-search` |
| `mcp-server-slack` | Slack messages | `uv add mcp-server-slack` |
| `mcp-server-gmail` | Email | `uv add mcp-server-gmail` |
| `mcp-server-google-calendar` | Calendar | `uv add mcp-server-google-calendar` |

Full list: https://github.com/modelcontextprotocol/servers

---

## Runnable Example

**File:** `examples/patterns/mcp_example.py`

```bash
# Default — filesystem server with demo files, 5 preset questions
uv run python examples/patterns/mcp_example.py

# Interactive — type your own questions
uv run python examples/patterns/mcp_example.py --interactive

# Point at your own directory
uv run python examples/patterns/mcp_example.py --dir /path/to/your/files

# Remote SSE server
uv run python examples/patterns/mcp_example.py --remote http://localhost:8000/sse

# Different provider
uv run python examples/patterns/mcp_example.py --provider openai
```

---

## When to Use MCP Agent

| Use case | MCP Agent? |
|----------|-----------|
| Tools are defined externally (not in your codebase) | Yes |
| You want to compose capabilities from multiple services | Yes |
| Tool set changes at runtime or per deployment | Yes |
| You control all tools and they are simple Python functions | No — use ReAct with @tool |
| Fixed routing between known intents | No — use Router |

---

## Running the Tests

```bash
uv run pytest tests/test_mcp_agent.py -m unit    # fast, no MCP server
uv run pytest tests/test_mcp_agent.py -m smoke   # requires uvx
uv run pytest tests/test_mcp_agent.py
```

### What is tested

| Test class | Mark | What it covers |
|------------|------|----------------|
| `TestDataclasses` | unit | ToolInfo, ResourceInfo, McpAgentResult, bundle.describe_tools |
| `TestSystemPromptBuilder` | unit | Tool names in prompt, OUT_OF_SCOPE instruction |
| `TestOutOfScopeResponse` | unit | Reason parsing, server list, how-to-add, domain suggestion |
| `TestBuildMcpAgent` | unit | Graph compiles (mocked tools), has agent+tools nodes |
| `TestRunMcpAgent` | unit | Returns McpAgentResult, detects OUT_OF_SCOPE, formats response |
| `TestMcpFilesystemSmoke` | smoke | Real filesystem server, tool discovery, file read, out-of-scope |

---

## References

- [langchain-mcp-adapters PyPI](https://pypi.org/project/langchain-mcp-adapters/)
- [langchain-mcp-adapters GitHub](https://github.com/langchain-ai/langchain-mcp-adapters)
- [MCP server list](https://github.com/modelcontextprotocol/servers)
- [LangChain MCP docs](https://docs.langchain.com/oss/python/langchain/mcp)
- [Pattern 1: ReAct Agent](01-react-agent.md)
- [Pattern 4: Multi-Agent Orchestrator](04-multi-agent.md)