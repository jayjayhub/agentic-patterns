# Pattern 1: ReAct Agent (Reason + Act)

## Versions

| Package | Version |
|---------|---------|
| `langgraph` | >= 0.3.0 |
| `langchain-core` | >= 0.3.0 |
| `langchain-anthropic` / `langchain-openai` / `langchain-ollama` | >= 0.3.0 |
| Python | >= 3.11 |

---

## What Is ReAct?

ReAct (Reasoning + Acting) is the foundational agentic loop, introduced in:

> Yao et al., *"ReAct: Synergizing Reasoning and Acting in Language Models"* (2022)
> [arxiv.org/abs/2210.03629](https://arxiv.org/abs/2210.03629)

The agent interleaves two steps in a loop:

1. **Reason** — the LLM reads the conversation history and decides what to do next
2. **Act** — the LLM either calls a tool OR produces a final answer

When a tool is called, the result is observed (appended to history) and the loop repeats.
When the LLM produces text with no tool calls, the loop ends.

```
[User Input]
     |
  [agent]  <─────────────────────────────┐
     |                                   │
  tool calls?                            │
  YES |  NO                              │
  [tools] ──── (tool result observed) ──┘
               NO tool calls
     |
  [END] → Final Answer
```

---

## Why StateGraph Instead of create_react_agent?

`langgraph.prebuilt.create_react_agent` was **deprecated in LangGraph v1.0**.
The suggested replacement `langchain.agents.create_agent` was **removed in langchain v1.1.0**.

This project builds directly on `StateGraph`, which is the stable underlying primitive
that both deprecated wrappers were built on. This gives you:

- No deprecation warnings
- Explicit, readable loop logic
- Easy extension (add nodes, custom routing, interrupts) without refactoring
- The same foundation used by every other pattern in this project

---

## LCEL Alternative (for reference only)

Before LangGraph, the same loop was built with LangChain Expression Language (LCEL):

```python
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])
agent  = create_tool_calling_agent(llm, tools, prompt)
runner = AgentExecutor(agent=agent, tools=tools, verbose=True)
runner.invoke({"input": "What is 2 + 2?", "chat_history": []})
```

**Limitations vs StateGraph:**

| Concern | LCEL / AgentExecutor | StateGraph |
|---------|----------------------|------------|
| Native streaming of steps | No | Yes |
| Multi-turn memory | Manual | Built-in (MemorySaver) |
| Human-in-the-loop | Not supported | Built-in (interrupt_before) |
| Custom branching | Not supported | Full control |
| Deprecation status | Deprecated (0.2+) | Stable |

---

## Implementation

**File:** `src/agentic_patterns/patterns/react_agent.py`

### Public API

```python
build_react_agent(llm, tools, system_prompt) -> CompiledStateGraph
run_react_agent(graph, user_input, thread_id, stream) -> str
```

### build_react_agent()

Builds and compiles the LangGraph StateGraph. Accepts any `BaseChatModel`
from `get_llm()` and a list of `@tool`-decorated functions.

```python
from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.react_agent import build_react_agent

llm   = get_llm("anthropic")
graph = build_react_agent(llm, tools=[my_tool], system_prompt="You are a helpful assistant.")
```

### run_react_agent()

Invokes the compiled graph and returns the final answer as a plain string.
Pass the same `thread_id` across calls to maintain conversation history.

```python
from agentic_patterns.patterns.react_agent import run_react_agent

answer = run_react_agent(graph, "What is 17 + 25?", thread_id="session-1")
print(answer)  # "17 + 25 = 42"
```

---

## How to Use This Pattern

### Step 1 — Define your tools

```python
from langchain_core.tools import tool

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

@tool
def search_web(query: str) -> str:
    """Search the web and return a result summary."""
    # your search logic here
    return f"Results for: {query}"
```

Each `@tool` function needs a docstring — the LLM reads it to decide when to call the tool.

### Step 2 — Build the agent

```python
from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.react_agent import build_react_agent

llm   = get_llm()           # defaults to Ollama
graph = build_react_agent(
    llm,
    tools=[add, search_web],
    system_prompt="You are a helpful research assistant.",
)
```

### Step 3 — Run it

```python
from agentic_patterns.patterns.react_agent import run_react_agent

# Single turn
answer = run_react_agent(graph, "What is 17 + 25?")

# Multi-turn (same thread remembers previous messages)
run_react_agent(graph, "My name is JT.", thread_id="user-123")
answer = run_react_agent(graph, "What is my name?",  thread_id="user-123")
# answer contains "JT" because the prior message is in memory

# With streaming (prints intermediate steps to stdout)
answer = run_react_agent(graph, "Search for LangGraph tutorials", stream=True)
```

### Step 4 — Swap providers

The agent is provider-agnostic. Change the LLM with one line:

```python
llm = get_llm("anthropic", model="claude-haiku-4-5-20251001")   # fast, cheap
llm = get_llm("openai",    model="gpt-4o-mini")
llm = get_llm("ollama",    model="llama3.1")                     # local, free
```

---

## Memory and Thread IDs

The agent uses `MemorySaver` (in-process) as its checkpointer.
Messages within the same `thread_id` persist across invocations.

```python
# Each user session should have its own thread_id
graph = build_react_agent(llm, tools=[...])

run_react_agent(graph, "Hello, I'm JT.", thread_id="session-jt-001")
run_react_agent(graph, "What did I just say?", thread_id="session-jt-001")
# Returns something like: "You said 'Hello, I'm JT.'"
```

For production persistence (survives process restarts), replace `MemorySaver` with:

```python
from langgraph.checkpoint.sqlite import SqliteSaver
checkpointer = SqliteSaver.from_conn_string("checkpoints.db")
```

---

## LangSmith Tracing

When `LANGCHAIN_TRACING_V2=true` is set in `.env`, every `run_react_agent()` call
appears in your LangSmith dashboard with a full trace including:

- Each LLM call and its token count
- Every tool call and its result
- Latency per node
- The full message history

No code changes are needed. Tracing is automatic via the LangChain callback system.

---

## When to Use ReAct

| Use case | ReAct? |
|----------|--------|
| Single tool call needed | Yes |
| Multi-step tool chaining | Yes |
| Conversational agent with memory | Yes |
| Parallel tool execution | No — use multi-agent pattern |
| Complex conditional workflows | No — use Plan-and-Execute |
| Requires human approval mid-task | No — use Human-in-the-Loop |

---

## Running the Tests

```bash
# Unit tests only (no LLM calls, always fast)
uv run pytest tests/test_react_agent.py -m unit

# Smoke tests (real LLM calls, skipped if keys missing)
uv run pytest tests/test_react_agent.py -m smoke

# All tests
uv run pytest tests/test_react_agent.py
```

### What is tested

| Test class | Mark | What it covers |
|------------|------|----------------|
| `TestBuildReactAgent` | unit | Graph compiles, nodes exist, edge cases |
| `TestShouldContinueRouting` | unit | Routes to tools when tool calls present, ends correctly |
| `TestMemoryPersistence` | unit | Same thread accumulates messages; threads are isolated |
| `TestRunReactAgent` | unit | Returns string, stream mode works |
| `TestReactAgentAnthropicSmoke` | smoke | Real tool call, multi-turn memory |
| `TestReactAgentOllamaSmoke` | smoke | End-to-end with local model |

---

## Key Design Decisions

**1. StateGraph over prebuilt wrappers**
`create_react_agent` is deprecated. `StateGraph` is the stable primitive. Every
other pattern in this project extends this same graph structure.

**2. MemorySaver with thread_id**
Every agent has memory out of the box. Pass a unique `thread_id` per user/session.
No extra setup required for single-machine deployments.

**3. SystemMessage prepended on every call**
The system prompt is added inside `agent_node` on every invocation, not once at
build time. This ensures the model always has its instructions even as the
message list grows.

**4. Tool binding via bind_tools()**
`llm.bind_tools(tools)` attaches tool schemas to every API request.
This works identically across Anthropic, OpenAI, and Ollama providers.

---

## References

- [LangGraph StateGraph docs](https://langchain-ai.github.io/langgraph/reference/graphs/)
- [LangGraph ToolNode docs](https://langchain-ai.github.io/langgraph/reference/prebuilt/#toolnode)
- [LangGraph MemorySaver docs](https://langchain-ai.github.io/langgraph/reference/checkpoints/)
- [ReAct paper (arXiv)](https://arxiv.org/abs/2210.03629)