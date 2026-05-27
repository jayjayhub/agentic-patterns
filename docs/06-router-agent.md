# Pattern 6: Router / Dispatcher

## Versions

| Package | Version |
|---------|---------|
| `langgraph` | >= 0.3.0 |
| `langchain-core` | >= 0.3.0 |
| `pydantic` | >= 2.0.0 |
| Python | >= 3.11 |

---

## What Is the Router Pattern?

A single LLM call classifies the user input into one of N predefined intents,
then dispatches to the matching handler. No loop, no tools, no planning:

```
user input → [classify] → intent → [handler] → response
```

This is the right pattern when you have clearly separated intents and want
to route cheaply without spinning up a full agent loop for every request.

---

## Deprecated Alternatives

| Old API | Status | Replacement |
|---------|--------|-------------|
| `LLMRouterChain` | Deprecated LangChain 0.2 | `with_structured_output` + `StateGraph` |
| `MultiPromptChain` | Deprecated LangChain 0.2 | Handler registry + conditional edges |
| `RunnableBranch` | Still works but verbose | `StateGraph` with conditional edges |

This implementation uses the modern approach: structured output classifier + handler registry + StateGraph.

---

## How This Differs from Multi-Agent

| Concern | Multi-Agent | Router |
|---------|------------|--------|
| Number of LLM calls | Many (supervisor + each specialist) | Two (classify + handler) |
| Loop | Yes — supervisor routes multiple times | No — one classify, one dispatch |
| State across hops | Yes — accumulates | No — stateless per request |
| Handlers have tools | Yes | No (by default) |
| Best for | Complex tasks needing different expertise | Fixed intents, high volume, low latency |

---

## Built-in Routes

| Route | Handles |
|-------|---------|
| `technical` | API errors, how-to guides, code help |
| `billing` | Pricing, payments, invoices, refunds |
| `general` | Product info, features, company background |
| `out_of_scope` | Off-topic requests — declines politely |

---

## Implementation

**File:** `src/agentic_patterns/patterns/router_agent.py`

### Public API

```python
build_router(llm, routes, fallback_route) -> CompiledStateGraph
run_router(graph, user_input, thread_id)  -> RouterResult
default_routes()                          -> list[Route]
Route         # dataclass: name, description, handler, system_prompt
RouterResult  # result: user_input, intent, confidence, reasoning, response
```

### Route dataclass

```python
@dataclass
class Route:
    name:          str                              # unique identifier
    description:   str                              # what inputs this handles
    handler:       Callable[[str, BaseChatModel], str]  # (user_input, llm) → response
    system_prompt: str = ""                         # optional, for _make_llm_handler
```

### RouterResult

```python
@dataclass
class RouterResult:
    user_input:   str
    intent:       str    # classified route name
    confidence:   float  # 0.0 to 1.0
    reasoning:    str    # one sentence from the classifier
    response:     str    # handler's response
    handler_name: str    # which handler ran
```

---

## How to Use This Pattern

### Step 1 — Build with default routes

```python
from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.router_agent import build_router

llm   = get_llm("anthropic")
graph = build_router(llm)
```

### Step 2 — Run it

```python
from agentic_patterns.patterns.router_agent import run_router

result = run_router(graph, "Why was I charged twice?")

print(f"Intent:     {result.intent}")          # "billing"
print(f"Confidence: {result.confidence:.0%}")  # "94%"
print(f"Response:   {result.response}")
```

### Step 3 — Add custom routes

```python
from agentic_patterns.patterns.router_agent import Route, default_routes, build_router

routes = default_routes() + [
    Route(
        name="returns",
        description="Questions about returning products, refunds, and exchanges.",
        handler=lambda user_input, llm: "Visit returns.example.com within 30 days.",
    )
]
graph = build_router(llm, routes=routes)
```

### Step 4 — Use a complex handler

Handlers are plain functions. You can call any pattern inside them:

```python
from agentic_patterns.patterns.react_agent import build_react_agent, run_react_agent

def agent_handler(user_input: str, llm) -> str:
    """Route technical questions to a full ReAct agent with tools."""
    agent = build_react_agent(llm, tools=[my_tool])
    return run_react_agent(agent, user_input)

routes = [
    Route("technical", "Technical questions", agent_handler),
    Route("general",   "General questions",   lambda q, l: "Generic response"),
]
graph = build_router(llm, routes=routes)
```

### Step 5 — Swap providers

```python
llm = get_llm("openai",    model="gpt-4o-mini")
llm = get_llm("ollama",    model="llama3.1")
llm = get_llm("anthropic", model="claude-haiku-4-5-20251001")
```

---

## Runnable Example

**File:** `examples/patterns/router_example.py`

```bash
# Batch mode — routes 5 test inputs and shows accuracy
uv run python examples/patterns/router_example.py

# Interactive mode — type your own inputs
uv run python examples/patterns/router_example.py --interactive

# Different provider
uv run python examples/patterns/router_example.py --provider openai
uv run python examples/patterns/router_example.py --provider ollama --interactive
```

**Batch output example:**

```
Input: I'm getting a 500 error when calling the /users endpoint...
✓ Intent: technical  confidence: 97%  API error is a technical issue.
┌─────────────────────────────────────────┐
│ A 500 error indicates a server-side...  │
└─────────────────────────────────────────┘

Input: Why was I charged $49 instead of $29 this month?
✓ Intent: billing  confidence: 99%  Charge discrepancy is a billing issue.
...

Routing Summary
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━┓
┃ Input               ┃ Expected ┃ Got      ┃ Confidence ┃ Correct?┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━┩
│ 500 error on /users │ technical│ technical│ 97%        │ Yes     │
...
Accuracy: 5/5 (100%)
```

---

## When to Use Router

| Use case | Router? |
|----------|---------|
| Multiple distinct intents with different response strategies | Yes |
| High-volume classification (cost and latency matter) | Yes |
| Simple FAQ or intent routing | Yes |
| Task needs multiple back-and-forth tool calls | No — use ReAct |
| Intents overlap heavily and hard to separate | No — use Multi-Agent |
| Response quality is the priority, not speed | No — use Reflection |

---

## Running the Tests

```bash
uv run pytest tests/test_router_agent.py -m unit
uv run pytest tests/test_router_agent.py -m smoke
uv run pytest tests/test_router_agent.py
```

### What is tested

| Test class | Mark | What it covers |
|------------|------|----------------|
| `TestRouteDecisionSchema` | unit | Confidence bounds, valid schema |
| `TestRouteDataclass` | unit | Route and RouterResult fields |
| `TestDefaultRoutes` | unit | 4 routes, all callable, out_of_scope needs no LLM |
| `TestBuildRouter` | unit | Compiles, has classify + handler nodes, invalid fallback |
| `TestRoutingBehavior` | unit | Correct handler called, fallback on unknown intent |
| `TestRouterAnthropicSmoke` | smoke | Real classification for each intent, custom route |
| `TestRouterOllamaSmoke` | smoke | End-to-end with local model |

---

## References

- [LangChain routing docs](https://python.langchain.com/docs/how_to/routing/)
- [LangGraph StateGraph](https://langchain-ai.github.io/langgraph/reference/graphs/)
- [Pattern 1: ReAct Agent](01-react-agent.md)
- [Pattern 4: Multi-Agent Orchestrator](04-multi-agent.md)