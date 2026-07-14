# Pattern 4: Multi-Agent Orchestrator (Supervisor + Specialists)

## Versions

| Package | Version |
|---------|---------|
| `langgraph` | >= 0.3.0 |
| `langchain-core` | >= 0.3.0 |
| `pydantic` | >= 2.0.0 |
| Python | >= 3.11 |

---

## What Is the Multi-Agent Pattern?

A supervisor agent receives the user task, dynamically decides which specialist
to delegate to, observes the result, and decides whether to route to another
specialist or return a final answer.

| Role | Responsibility |
|------|---------------|
| **Supervisor** | Reads the task, routes to the right specialist using structured output. Never executes tasks itself. |
| **CodeAgent** | Writes and executes Python code. Reuses `execute_python` from Pattern 2. |
| **MathAgent** | Solves quantitative problems via code execution. |
| **ResearchAgent** | Answers knowledge questions from training data. No tools. |

```
[START]
   |
[supervisor] <──────────────────────────────────────┐
   |                                                 │
next_agent?                                          │
"code"     → [code_agent]     → result appended ────┘
"math"     → [math_agent]     → result appended ────┘
"research" → [research_agent] → result appended ────┘
"DONE"     → [END] → final_answer
```

---

## How This Differs from Plan-and-Execute

| Concern | Plan-and-Execute | Multi-Agent |
|---------|-----------------|-------------|
| Planning | Upfront (all steps at once) | One step at a time |
| Routing driver | Replanner reviews completed steps | Supervisor routes after each call |
| Executor scope | One step at a time | Full task delegated to specialist |
| Adapts to results | Yes (replanning) | Yes (dynamic re-routing) |
| Best for | Linear multi-step tasks | Tasks needing different expertise |

---

## Supervisor Routing

The supervisor uses `with_structured_output(RoutingDecision)`:

```python
class RoutingDecision(BaseModel):
    next_agent:   Literal["code", "math", "research", "DONE"]
    instruction:  str   # specific sub-task for the chosen specialist
    final_answer: str   # populated only when next_agent="DONE"
    reasoning:    str   # one sentence explaining the decision (for traces)
```

`"DONE"` is the sentinel that ends the loop and returns `final_answer` to the user.

---

## Model Tiering (Production Tip)

Use a capable model for the supervisor (routing accuracy is critical) and a
cheaper model for workers (they only execute one focused task):

```python
supervisor_llm = get_llm("anthropic", model="claude-sonnet-4-6")
worker_llm     = get_llm("anthropic", model="claude-haiku-4-5-20251001")

graph = build_multi_agent(supervisor_llm, worker_llm)
```

When `worker_llm=None`, the supervisor model is used for all agents.

---

## Tool Reuse

`execute_python` from `reflection_agent.py` is imported and used by both
`code_agent` and `math_agent`. No duplication:

```python
from agentic_patterns.patterns.reflection_agent import execute_python
```

`research_agent` has no tools — it answers from the model's training knowledge.

---

## Implementation

**File:** `src/agentic_patterns/patterns/multi_agent.py`

### Public API

```python
build_multi_agent(supervisor_llm, worker_llm, max_iterations) -> CompiledStateGraph
run_multi_agent(graph, task, thread_id, verbose)               -> MultiAgentResult
```

### MultiAgentResult

```python
@dataclass
class MultiAgentResult:
    task:         str             # original user task
    final_answer: str             # supervisor's consolidated answer
    agent_calls:  list[AgentCall] # ordered list of all specialist invocations
    iterations:   int             # number of supervisor routing cycles
    success:      bool            # True if final_answer was produced
```

### AgentCall

```python
@dataclass
class AgentCall:
    agent:       str   # "code", "math", or "research"
    instruction: str   # what the specialist was asked to do
    output:      str   # what it returned
    success:     bool  # False if output starts with "ERROR:"
```

---

## How to Use This Pattern

### Step 1 — Build the orchestrator

```python
from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.multi_agent import build_multi_agent

# With model tiering (recommended for production)
supervisor_llm = get_llm("anthropic", model="claude-sonnet-4-6")
worker_llm     = get_llm("anthropic", model="claude-haiku-4-5-20251001")
graph = build_multi_agent(supervisor_llm, worker_llm, max_iterations=6)

# Single model (simpler, good for development)
llm   = get_llm("anthropic")
graph = build_multi_agent(llm)
```

### Step 2 — Run it

```python
from agentic_patterns.patterns.multi_agent import run_multi_agent

result = run_multi_agent(
    graph,
    task="Explain recursion, then write and run a recursive factorial function.",
    thread_id="session-1",
    verbose=True,
)

print(result.final_answer)
print(f"Agents used: {', '.join({c.agent for c in result.agent_calls})}")
```

### Step 3 — Inspect agent calls

```python
for call in result.agent_calls:
    print(f"[{call.agent}] {call.instruction[:60]}")
    print(f"  → {call.output[:80]}")
```

### Step 4 — Swap providers

```python
llm   = get_llm("ollama",    model="llama3.1")
llm   = get_llm("openai",    model="gpt-4o-mini")
graph = build_multi_agent(llm)
```

---

## Runnable Example

**File:** `examples/patterns/multi_agent_example.py`

Three built-in tasks:

| Task | Specialists expected |
|------|---------------------|
| `code` | code_agent |
| `research` | research_agent |
| `mixed` | research_agent + code_agent |

```bash
# Run all tasks (Anthropic default, with model tiering)
uv run python examples/patterns/multi_agent_example.py

# Single task
uv run python examples/patterns/multi_agent_example.py --task mixed

# Disable model tiering (same model for supervisor and workers)
uv run python examples/patterns/multi_agent_example.py --no-tiering

# Local Ollama
uv run python examples/patterns/multi_agent_example.py --provider ollama --task research
```

---

## Circuit Breaker

`max_iterations` caps the number of supervisor routing cycles. If the supervisor
never returns `"DONE"` (e.g. keeps re-routing after each result), the graph
stops and returns whatever state it has reached:

```python
graph = build_multi_agent(llm, max_iterations=6)  # stop after 6 routing cycles
```

---

## When to Use Multi-Agent

| Use case | Multi-Agent? |
|----------|-------------|
| Task requires different expertise at different steps | Yes |
| You want routing decisions to adapt to intermediate results | Yes |
| Clear separation of specialist responsibilities | Yes |
| Simple single-tool task | No — use ReAct |
| Task has a fixed linear sequence of steps | No — use Plan-and-Execute |
| Output quality is the primary concern | No — use Reflection |
| Human approval needed between steps | No — use Human-in-the-Loop |

---

## Running the Tests

```bash
# Unit tests (no LLM calls)
uv run pytest tests/test_multi_agent.py -m unit

# Smoke tests (real LLM calls)
uv run pytest tests/test_multi_agent.py -m smoke

# All tests
uv run pytest tests/test_multi_agent.py
```

### What is tested

| Test class | Mark | What it covers |
|------------|------|----------------|
| `TestRoutingDecisionSchema` | unit | Valid agents, DONE sentinel, invalid names rejected |
| `TestDataclasses` | unit | AgentCall and MultiAgentResult field defaults |
| `TestBuildMultiAgent` | unit | Graph compiles, all nodes present, worker_llm default |
| `TestMultiAgentLoop` | unit | Routes to each specialist, DONE ends loop, circuit breaker |
| `TestMultiAgentAnthropicSmoke` | smoke | Real routing to code, research, multi-specialist tasks |
| `TestMultiAgentOllamaSmoke` | smoke | End-to-end with local model |

---

## References

- [LangGraph StateGraph docs](https://langchain-ai.github.io/langgraph/reference/graphs/)
- [Multi-Agent Supervisor vs Swarm (DEV Community)](https://dev.to/focused_dot_io/multi-agent-orchestration-in-langgraph-supervisor-vs-swarm-tradeoffs-and-architecture-1b7e)
- [Pattern 1: ReAct Agent](01-react-agent.md)
- [Pattern 2: Reflection Agent](02-reflection-agent.md)
- [Pattern 3: Plan-and-Execute Agent](03-plan-execute-agent.md)