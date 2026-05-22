# Pattern 2: Reflection / Self-Critique Agent

## Versions

| Package | Version |
|---------|---------|
| `langgraph` | >= 0.3.0 |
| `langchain-core` | >= 0.3.0 |
| Python | >= 3.11 |

> `langchain_experimental.PythonREPLTool` is NOT used. It pins
> `langchain-core < 0.4` which breaks LangGraph 1.x. Code execution
> is implemented via a custom `@tool` wrapping `subprocess`.

---

## Structured Output

All LLM responses use `llm.with_structured_output(PydanticModel)` — no JSON parsing, no markdown fence cleanup, no fragile string handling.

```python
# OLD approach (fragile — string parsing)
response = llm.invoke(messages)
data = json.loads(response.content)   # breaks if LLM adds preamble

# NEW approach (structured output — validated Pydantic instance)
structured_llm = llm.with_structured_output(GenerateResponse)
response: GenerateResponse = structured_llm.invoke(messages)
print(response.code)          # always a str, Pydantic-validated
print(response.explanation)   # always a str, Pydantic-validated
```

Two schemas are defined:

```python
class GenerateResponse(BaseModel):
    code: str         = Field(description="Complete Python source code.")
    explanation: str  = Field(description="2-3 sentence plain English description.")

class CritiqueResponse(BaseModel):
    passed: bool           = Field(description="True if score >= 8 and no critical issues.")
    score: int             = Field(ge=1, le=10, description="Quality score 1-10.")
    issues: list[str]      = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
```

`with_structured_output()` uses the provider's native tool-calling API under the hood.
**All models used with this pattern must support tool calling.**

---

## What Is the Reflection Pattern?

Instead of returning a first-pass answer, the agent reviews and improves
its own output before returning it. For code generation this means:

1. **Generate** — write an initial Python implementation
2. **Critique** — score the code against a quality rubric
3. **Execute** — run the code and capture output or errors
4. **Revise** — build an enriched prompt from critique + errors
5. **Loop** — repeat until the critique passes or max iterations is reached

```
[START]
   |
[generate]
   |
[critique]
   |
[execute]
   |
passed AND no exec error?
  YES → [END]
  NO  → [revise] → [generate]  (loop, up to max_iterations)
```

---

## How This Differs from ReAct

| Concern | ReAct | Reflection |
|---------|-------|------------|
| Loop driver | LLM decides (tool_calls) | Python routing logic |
| Purpose | General tool use | Quality improvement |
| Memory across steps | Message history | Typed state fields |
| Tools | Any @tool functions | `execute_python` built-in |
| When to use | Open-ended tasks | Output quality matters |

In ReAct, the LLM decides when to call tools. In Reflection, the graph
controls the loop — the LLM only generates, critiques, and revises.

---

## Why Not PythonREPLTool?

`langchain_experimental.tools.python.tool.PythonREPLTool` pins
`langchain-core < 0.4`, which is incompatible with LangGraph 1.x.

This project uses a custom `execute_python` tool built on `subprocess`:

```python
@tool
def execute_python(code: str) -> str:
    """Execute Python code and return stdout or the error message."""
    # runs in isolated subprocess with 10s timeout
    # returns "SUCCESS:\n<output>" or "ERROR:\n<traceback>"
```

Benefits over PythonREPLTool:
- No dependency conflicts
- Isolated process (crashes do not affect the agent)
- 10-second timeout prevents infinite loops
- Reusable in other patterns (exported from `agentic_patterns.patterns.reflection_agent`)

---

## Implementation

**File:** `agentic_patterns/patterns/reflection_agent.py`

### Public API

```python
build_reflect_agent(llm, system_prompt, max_iterations) -> CompiledStateGraph
run_reflect_agent(graph, task, thread_id, verbose)       -> ReflectionResult
execute_python                                           # @tool, importable
```

### ReflectionResult

```python
@dataclass
class ReflectionResult:
    code:        str    # final Python source code
    explanation: str    # plain English description
    iterations:  int    # how many cycles ran
    passed:      bool   # True if critique passed within max_iterations
    exec_output: str    # stdout from the final execution
    exec_error:  str    # stderr if execution failed
```

---

## How to Use This Pattern

### Step 1 — Build the agent

```python
from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.reflection_agent import build_reflect_agent

llm   = get_llm("anthropic")
graph = build_reflect_agent(
    llm,
    max_iterations=3,   # stop after 3 generate/critique cycles
)
```

### Step 2 — Run it

```python
from agentic_patterns.patterns.reflection_agent import run_reflect_agent

result = run_reflect_agent(
    graph,
    task="Write a function called flatten(nested) that flattens an arbitrarily nested list.",
    thread_id="session-1",
    verbose=True,       # prints iteration progress to stdout
)

print(result.code)
print(f"Passed: {result.passed} in {result.iterations} iteration(s)")
print(f"Output: {result.exec_output}")
```

### Step 3 — Use execute_python as a standalone tool

```python
from agentic_patterns.patterns.reflection_agent import execute_python

output = execute_python.invoke({"code": "print(2 + 2)"})
# "SUCCESS:\n4"

output = execute_python.invoke({"code": "1/0"})
# "ERROR:\nZeroDivisionError: division by zero"
```

### Step 4 — Swap providers

```python
llm = get_llm("ollama",    model="llama3.1")                   # local
llm = get_llm("anthropic", model="claude-haiku-4-5-20251001")  # fast
llm = get_llm("openai",    model="gpt-4o-mini")
```

---

## State Fields Explained

The `ReflectionState` TypedDict tracks these fields across nodes:

| Field | Set by | Purpose |
|-------|--------|---------|
| `task` | initial / `revise_node` | The coding task (enriched on revision) |
| `code` | `generate_node` | Current Python source code |
| `explanation` | `generate_node` | Generator's description |
| `critique` | `critique_node` | Formatted critique string |
| `exec_output` | `execute_node` | stdout from last execution |
| `exec_error` | `execute_node` | stderr from last execution |
| `passed` | `critique_node` / `execute_node` | True when quality bar is met |
| `iterations` | `generate_node` | Loop counter |

---

## The Revision Prompt Design

The key to making reflection work is what gets passed to the LLM on
revision. `revise_node` builds an enriched prompt that includes:

1. The original task (so the LLM never loses the spec)
2. The previous code (so it can see what to improve)
3. The critique (issues and suggestions)
4. The execution error if any (most actionable feedback)

```
ORIGINAL TASK:
Write a function called flatten(nested)...

PREVIOUS CODE (iteration 1):
```python
def flatten(nested):
    result = []
    ...
```

CRITIQUE:
Score: 6/10 | Passed: False
Issues: ['Does not handle non-list iterables', 'Missing docstring']
Suggestions: ['Use isinstance check', 'Add docstring']

EXECUTION ERROR:
TypeError: argument of type 'int' is not iterable
```

This is richer than simply repeating the task and forces targeted improvement.

---

## When to Use Reflection

| Use case | Reflection? |
|----------|-------------|
| Code generation where correctness matters | Yes |
| Writing where quality and style matter | Yes |
| Structured output that needs validation | Yes |
| Simple single-turn answers | No — overhead not worth it |
| Tasks needing external tools (search, APIs) | No — use ReAct |
| Multi-agent pipelines | No — use Multi-Agent pattern |

---

## LangSmith Tracing

When `LANGCHAIN_TRACING_V2=true` is set, every node execution appears
in LangSmith including:

- Each generate/critique/execute/revise call
- Token usage per LLM call
- The full state at each node transition
- Total iterations and latency

---

## Running the Tests

```bash
# Unit tests (no LLM calls, always fast)
uv run pytest tests/test_reflection_agent.py -m unit

# Smoke tests (real LLM calls)
uv run pytest tests/test_reflection_agent.py -m smoke

# All tests
uv run pytest tests/test_reflection_agent.py
```

### What is tested

| Test class | Mark | What it covers |
|------------|------|----------------|
| `TestExecutePythonTool` | unit | Success, errors, syntax errors, no-output, multiline |
| `TestBuildReflectAgent` | unit | Graph compiles, nodes exist, max_iterations accepted |
| `TestReflectionLoop` | unit | Passes on first try, stops at max, exec error overrides critique |
| `TestReflectionResult` | unit | Returns correct dataclass with all fields |
| `TestReflectionAnthropicSmoke` | smoke | Real code generation, edge case handling |
| `TestReflectionOllamaSmoke` | smoke | End-to-end with local model |

---

## References

- [LangGraph StateGraph docs](https://langchain-ai.github.io/langgraph/reference/graphs/)
- [Python subprocess docs](https://docs.python.org/3/library/subprocess.html)
- [Reflexion paper — Shinn et al. 2023](https://arxiv.org/abs/2303.11366)
- [ReAct pattern](docs/01-react-agent.md)