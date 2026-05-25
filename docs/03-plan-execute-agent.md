# Pattern 3: Plan-and-Execute Agent (with Replanning)

## Versions

| Package | Version |
|---------|---------|
| `langgraph` | >= 0.3.0 |
| `langchain-core` | >= 0.3.0 |
| `pydantic` | >= 2.0.0 |
| Python | >= 3.11 |

---

## What Is Plan-and-Execute?

A two-role architecture that separates **thinking** from **doing**:

| Role | Responsibility |
|------|---------------|
| **Planner** | Strategic LLM — decomposes the goal into ordered steps |
| **Executor** | Tactical LLM — runs one step at a time using tools |
| **Replanner** | Strategic LLM — reviews progress, updates the plan or declares done |

Unlike ReAct (where the LLM both reasons and acts in one loop), Plan-and-Execute
makes planning an explicit, auditable first-class step. The executor never sees
the full goal — only the current step. This keeps execution focused and reduces
hallucination on complex multi-step tasks.

```
[START]
   |
[planner]           creates initial ordered step list
   |
[executor] <────────────────────────────────┐
   |                                        │
[replanner]                                 │
   |                                        │
is_complete=True?  NO → update plan ────────┘
YES
   |
[END] → final_answer
```

---

## Replanning on Failure

After each executor step, the replanner receives:

- The original goal
- All completed steps and their outputs
- The remaining planned steps

The replanner can:
- **Declare complete** — set `is_complete=True` and write a `final_answer`
- **Update the plan** — rewrite `remaining_steps` based on what was learned

A **circuit breaker** (`max_replans`) stops the loop if the replanner never
declares complete, preventing infinite loops.

---

## Structured Output

All LLM roles use `with_structured_output()` with Pydantic models:

```python
class Plan(BaseModel):
    steps: list[str]          # ordered steps to accomplish the goal

class ReplanDecision(BaseModel):
    is_complete: bool         # True = done, False = continue
    remaining_steps: list[str]
    final_answer: str         # populated when is_complete=True

class StepResult(BaseModel):
    step: str
    output: str
    success: bool
```

---

## How This Differs from ReAct and Reflection

| Concern | ReAct | Reflection | Plan-and-Execute |
|---------|-------|------------|-----------------|
| Loop driver | LLM tool_calls | Python routing | Python routing |
| Planning | Implicit (per step) | None | Explicit upfront |
| Replanning | No | No | Yes (on failure) |
| Executor scope | Full conversation | Full task | One step only |
| Best for | Open-ended tool use | Output quality | Multi-step goals |

---

## Tool Reuse

`execute_python` from `reflection_agent.py` is imported and used as the
default tool — no duplication:

```python
from agentic_patterns.patterns.reflection_agent import execute_python
```

You can also pass your own tools:

```python
graph = build_plan_execute_agent(llm, tools=[execute_python, my_search_tool])
```

---

## Implementation

**File:** `src/agentic_patterns/patterns/plan_execute_agent.py`

### Public API

```python
build_plan_execute_agent(llm, tools, max_replans) -> CompiledStateGraph
run_plan_execute_agent(graph, goal, thread_id, verbose) -> PlanExecuteResult
```

### PlanExecuteResult

```python
@dataclass
class PlanExecuteResult:
    goal:            str              # original user goal
    initial_plan:    list[str]        # steps from the first planner call
    completed_steps: list[StepResult] # each step's output and success flag
    final_answer:    str              # replanner's conclusion
    replans:         int              # how many times the plan was updated
    success:         bool             # True if final_answer was produced
```

---

## How to Use This Pattern

### Step 1 — Build the agent

```python
from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.plan_execute_agent import build_plan_execute_agent

llm   = get_llm("anthropic")
graph = build_plan_execute_agent(
    llm,
    max_replans=3,       # circuit breaker
)
```

### Step 2 — Run it

```python
from agentic_patterns.patterns.plan_execute_agent import run_plan_execute_agent

result = run_plan_execute_agent(
    graph,
    goal="Write and execute a Python function that computes the sum of 1 to 10.",
    thread_id="session-1",
    verbose=True,
)

print(result.final_answer)
print(f"Steps completed: {len(result.completed_steps)}")
print(f"Replans needed:  {result.replans}")
```

### Step 3 — Inspect each step

```python
for step in result.completed_steps:
    status = "OK" if step.success else "FAIL"
    print(f"[{status}] {step.step}")
    print(f"       {step.output[:80]}")
```

### Step 4 — Add custom tools

```python
from langchain_core.tools import tool

@tool
def search_docs(query: str) -> str:
    """Search internal documentation."""
    return "Result for: " + query

graph = build_plan_execute_agent(llm, tools=[execute_python, search_docs])
```

### Step 5 — Swap providers

```python
llm = get_llm("ollama",    model="llama3.1")
llm = get_llm("anthropic", model="claude-haiku-4-5-20251001")
llm = get_llm("openai",    model="gpt-4o-mini")
```

---

## Verbose Output Example

```
============================================================
Goal: Write and execute a Python function that computes the sum of 1 to 10.
============================================================

[Planner] 3 steps:
  1. Write a Python function called sum_to_n(n) that returns the sum of 1 to n
  2. Execute the function with n=10 and print the result
  3. Verify the output equals 55

[Executor] Running: Write a Python function...
           Remaining after this: 2 step(s)

[Executor] Running: Execute the function with n=10...
           Remaining after this: 1 step(s)

[Replanner #1] Complete: True
  Answer: The function sum_to_n(10) returns 55, which is correct.
```

---

## When to Use Plan-and-Execute

| Use case | Plan-and-Execute? |
|----------|-------------------|
| Multi-step tasks with clear subtasks | Yes |
| Tasks where step order matters | Yes |
| Goals requiring different tools per step | Yes |
| Simple single-step tasks | No — ReAct is simpler |
| Tasks needing output quality improvement | No — use Reflection |
| Real-time human approval between steps | No — use Human-in-the-Loop |

---

## Running the Tests

```bash
# Unit tests (no LLM calls)
uv run pytest tests/test_plan_execute_agent.py -m unit

# Smoke tests (real LLM calls)
uv run pytest tests/test_plan_execute_agent.py -m smoke

# All tests
uv run pytest tests/test_plan_execute_agent.py
```

### What is tested

| Test class | Mark | What it covers |
|------------|------|----------------|
| `TestStructuredOutputSchemas` | unit | Plan, StepResult, ReplanDecision validation |
| `TestBuildPlanExecuteAgent` | unit | Graph compiles, nodes exist, tools wired |
| `TestPlanExecuteLoop` | unit | Success path, plan recorded, circuit breaker |
| `TestExecutePythonReuse` | unit | Confirms no duplication of execute_python |
| `TestPlanExecuteAnthropicSmoke` | smoke | Real planning, execution, and replanning |
| `TestPlanExecuteOllamaSmoke` | smoke | End-to-end with local model |

---

## References

- [LangGraph Plan-and-Execute tutorial](https://langchain-ai.github.io/langgraph/tutorials/plan-and-execute/plan-and-execute/)
- [LangGraph StateGraph docs](https://langchain-ai.github.io/langgraph/reference/graphs/)
- [Wang et al. "Plan-and-Solve Prompting" (2023)](https://arxiv.org/abs/2305.04091)
- [Pattern 1: ReAct Agent](01-react-agent.md)
- [Pattern 2: Reflection Agent](02-reflection-agent.md)