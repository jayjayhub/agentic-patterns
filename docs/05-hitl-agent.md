# Pattern 5: Human-in-the-Loop Agent (Conditional Interrupts)

## Versions

| Package | Version |
|---------|---------|
| `langgraph` | >= 0.3.0 |
| `langchain-core` | >= 0.3.0 |
| `pydantic` | >= 2.0.0 |
| Python | >= 3.11 |

---

## What Is Human-in-the-Loop?

An agent that pauses execution at **conditional checkpoints** and waits for
a human to approve, reject, or edit a proposed action before continuing.

Unlike static breakpoints (`interrupt_before` / `interrupt_after` which pause
at fixed node boundaries), this pattern uses `interrupt()` **inside node logic**
— pausing only when a runtime condition is met.

---

## How interrupt() Works

```
Agent proposes action → risk_gate_node called
   │
   ├── risk < threshold  → auto-approve, continue immediately
   │
   └── risk >= threshold → interrupt(ApprovalRequest)
                              graph FREEZES, state serialised
                              ApprovalRequest returned to caller
                                │
                          human reads request, returns ApprovalDecision
                                │
                          Command(resume=decision) passed to graph
                          node re-executes from top
                          interrupt() returns decision immediately
                                │
                          approved  → executor runs the action
                          rejected  → planner replans with feedback
                          edited    → executor runs with new args
```

---

## Critical: Idempotency Before interrupt()

When a node resumes, it re-executes from the beginning of the function.
Side effects placed before `interrupt()` will run **twice**. This implementation
places all side effects **after** the `interrupt()` call:

```python
def risk_gate_node(state):
    # SAFE before interrupt() — read-only
    proposal = state["proposal"]
    request  = ApprovalRequest(...)

    # PAUSE — may re-execute from top on resume
    decision = interrupt(request)

    # SAFE — side effects only after interrupt() returns
    if decision.approved:
        trail.append({...})
```

---

## Risk Classification

| Level | Meaning | Example |
|-------|---------|---------|
| `LOW` | Safe, reversible, read-only | `print()`, read a file |
| `MEDIUM` | Minor side effects | Write to local state |
| `HIGH` | Significant / hard to reverse | External API call, file write |
| `CRITICAL` | Irreversible / destructive | Delete data, financial transaction |

The `risk_threshold` parameter controls which levels trigger an interrupt:

| Threshold | Interrupts on |
|-----------|--------------|
| `"MEDIUM"` | MEDIUM, HIGH, CRITICAL |
| `"HIGH"` | HIGH, CRITICAL only |
| `"CRITICAL"` | CRITICAL only |

---

## Graph Structure

```
[START] → [planner] → [risk_gate] → LOW: auto-approve → [executor] → [replanner] → done? [END]
                                  → HIGH: interrupt()  →  approved  → [executor]
                                                       →  rejected  → [planner]
                                                       →  edited    → [executor]
```

---

## Implementation

**File:** `src/agentic_patterns/patterns/hitl_agent.py`

### Public API

```python
build_hitl_agent(llm, tools, risk_threshold, max_iterations) -> CompiledStateGraph
run_hitl_agent(graph, goal, thread_id, approval_callback, verbose) -> HitlResult
cli_approval_callback(request)  # default stdin/stdout handler
```

### Key types

```python
@dataclass
class ApprovalRequest:
    action, tool_name, tool_args, risk_level, risk_reason, thread_id

@dataclass
class ApprovalDecision:
    approved: bool
    edited_args: dict | None   # replace tool_args before executing
    justification: str          # required for CRITICAL
    feedback: str               # for agent when rejecting

@dataclass
class HitlResult:
    goal, final_answer, audit_trail, iterations, interrupts, success
```

---

## How to Use This Pattern

### Step 1 — Build the agent

```python
from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.hitl_agent import build_hitl_agent

llm   = get_llm("anthropic")
graph = build_hitl_agent(llm, risk_threshold="MEDIUM", max_iterations=6)
```

### Step 2 — Run with the CLI callback (interactive)

```python
from agentic_patterns.patterns.hitl_agent import run_hitl_agent

result = run_hitl_agent(
    graph,
    goal="Delete all logs older than 30 days from /var/log/app/.",
    thread_id="session-1",
)
print(result.final_answer)
```

### Step 3 — Replace the callback for production

```python
from agentic_patterns.patterns.hitl_agent import ApprovalRequest, ApprovalDecision

def slack_approval_callback(request: ApprovalRequest) -> ApprovalDecision:
    ts  = slack_client.post_message(channel="#ops", text=f"Approve? {request.action}")
    rsp = wait_for_slack_response(ts)
    return ApprovalDecision(approved=rsp["action"] == "approve", feedback=rsp.get("comment"))

result = run_hitl_agent(graph, goal, approval_callback=slack_approval_callback)
```

### Step 4 — Inspect the audit trail

```python
for entry in result.audit_trail:
    print(f"[{entry.risk_level}] {entry.action} → {entry.decision}")
    print(f"  Output: {entry.output[:60]}")
```

---

## Runnable Example

**File:** `examples/patterns/hitl_example.py`

| Mode | What happens |
|------|-------------|
| `interactive` | You type approve/reject/edit in the terminal |
| `auto-approve` | All interrupts approved automatically |
| `auto-reject` | First interrupt rejected, then approved (shows replanning) |

```bash
uv run python examples/patterns/hitl_example.py                      # interactive
uv run python examples/patterns/hitl_example.py --mode auto-approve
uv run python examples/patterns/hitl_example.py --mode auto-reject
uv run python examples/patterns/hitl_example.py --threshold HIGH --mode auto-approve
uv run python examples/patterns/hitl_example.py --provider ollama --mode auto-approve
```

---

## When to Use Human-in-the-Loop

| Use case | HITL? |
|----------|-------|
| Agent takes irreversible actions (delete, send, pay) | Yes |
| Compliance / audit trail required | Yes |
| Fully automated safe pipelines | No |
| Output quality improvement | No — use Reflection |
| Multi-step task sequencing | No — use Plan-and-Execute |

---

## Running the Tests

```bash
uv run pytest tests/test_hitl_agent.py -m unit    # fast, no LLM calls
uv run pytest tests/test_hitl_agent.py -m smoke   # real LLM calls
uv run pytest tests/test_hitl_agent.py            # all
```

### What is tested

| Test class | Mark | What it covers |
|------------|------|----------------|
| `TestStructuredOutputSchemas` | unit | ActionProposal, ReplannerDecision |
| `TestApprovalDataclasses` | unit | ApprovalRequest, ApprovalDecision |
| `TestBuildHitlAgent` | unit | Graph compiles, nodes, thresholds |
| `TestRiskThreshold` | unit | Auto-approve, interrupt trigger, rejection |
| `TestHitlResult` | unit | HitlResult type, AuditEntry, tool reuse |
| `TestHitlAnthropicSmoke` | smoke | Real HITL flow, audit trail |
| `TestHitlOllamaSmoke` | smoke | End-to-end with local model |

---

## References

- [LangGraph interrupt() docs](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [LangGraph interrupt() blog post](https://www.langchain.com/blog/making-it-easier-to-build-human-in-the-loop-agents-with-interrupt)
- [LangGraph Command type](https://langchain-ai.github.io/langgraph/reference/types/#langgraph.types.Command)
- [Pattern 1: ReAct Agent](01-react-agent.md)
- [Pattern 3: Plan-and-Execute](03-plan-execute-agent.md)
- [Pattern 4: Multi-Agent Orchestrator](04-multi-agent.md)