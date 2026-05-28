# agentic-patterns

A personal learning project to build, study, and reuse agentic patterns
built on LangChain / LangGraph with LangSmith traceability.

## Project Structure

```
agentic-patterns/
├── main.py                        # entry point — verify setup, run smoke checks
├── pytest.ini                     # test config: marks, discovery, default options
├── requirements.txt
├── .env.example                   # copy to .env and fill in your keys
├── docs/                          # pattern documentation
│   └── 01-react-agent.md
├── examples/
│   └── patterns/
│       ├── plan_execute_example.py
│       ├── multi_agent_example.py
│       ├── hitl_example.py
│       ├── router_example.py
│       ├── mcp_example.py
│       └── skill_library_example.py
├── src/
│   └── agentic_patterns/
│       ├── __init__.py
│       ├── core/
│       │   ├── __init__.py
│       │   └── llm.py             # get_llm() factory — import this everywhere
│       └── patterns/
│           ├── __init__.py
│           ├── react_agent.py          # Pattern 1: ReAct
│           ├── reflection_agent.py     # Pattern 2: Reflection
│           ├── plan_execute_agent.py   # Pattern 3: Plan and Execute
│           ├── multi_agent.py          # Pattern 4: Multi-Agent Orchestrator
│           ├── hitl_agent.py           # Pattern 5: Human-in-the-Loop
│           ├── router_agent.py         # Pattern 6: Router / Dispatcher
│           ├── mcp_agent.py            # Pattern 7: MCP Agent
│           └── skill_library_agent.py  # Pattern 8: Skill Library
└── tests/
    ├── __init__.py
    ├── test_llm.py
    ├── test_react_agent.py
    ├── test_reflection_agent.py
    ├── test_plan_execute_agent.py
    ├── test_multi_agent.py
    ├── test_hitl_agent.py
    ├── test_router_agent.py
    ├── test_mcp_agent.py
    └── test_skill_library_agent.py
```

---

## Patterns

| # | Pattern | Status | Source | Docs | Tests | Example |
|---|---------|--------|--------|------|-------|---------|
| 0 | LLM Factory (`get_llm`) | done | `src/agentic_patterns/core/llm.py` | — | `tests/test_llm.py` | — |
| 1 | ReAct Agent | done | `src/agentic_patterns/patterns/react_agent.py` | [docs/01-react-agent.md](docs/01-react-agent.md) | `tests/test_react_agent.py` | — |
| 2 | Reflection / Self-Critique | done | `src/agentic_patterns/patterns/reflection_agent.py` | [docs/02-reflection-agent.md](docs/02-reflection-agent.md) | `tests/test_reflection_agent.py` | — |
| 3 | Plan and Execute | done | `src/agentic_patterns/patterns/plan_execute_agent.py` | [docs/03-plan-execute-agent.md](docs/03-plan-execute-agent.md) | `tests/test_plan_execute_agent.py` | `examples/patterns/plan_execute_example.py` |
| 4 | Multi-Agent Orchestrator | done | `src/agentic_patterns/patterns/multi_agent.py` | [docs/04-multi-agent.md](docs/04-multi-agent.md) | `tests/test_multi_agent.py` | `examples/patterns/multi_agent_example.py` |
| 5 | Human-in-the-Loop | done | `src/agentic_patterns/patterns/hitl_agent.py` | [docs/05-hitl-agent.md](docs/05-hitl-agent.md) | `tests/test_hitl_agent.py` | `examples/patterns/hitl_example.py` |
| 6 | Router / Dispatcher | done | `src/agentic_patterns/patterns/router_agent.py` | [docs/06-router-agent.md](docs/06-router-agent.md) | `tests/test_router_agent.py` | `examples/patterns/router_example.py` |
| 7 | MCP Agent | done | `src/agentic_patterns/patterns/mcp_agent.py` | [docs/07-mcp-agent.md](docs/07-mcp-agent.md) | `tests/test_mcp_agent.py` | `examples/patterns/mcp_example.py` |
| 8 | Skill Library Agent | done | `src/agentic_patterns/patterns/skill_library_agent.py` | [docs/08-skill-library-agent.md](docs/08-skill-library-agent.md) | `tests/test_skill_library_agent.py` | `examples/patterns/skill_library_example.py` |

---

## Quick Start

```bash
# 1. Create and activate a virtual environment with uv
uv venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. Install dependencies
uv pip install -r requirements.txt

# 3. Copy and fill in your keys
cp .env.example .env

# 4. Verify all providers are reachable
python main.py

# 5. Test a specific provider
python main.py --provider anthropic
python main.py --provider ollama --model llama3.1
```

---

## Running Tests

```bash
# All tests (unit + smoke, skips providers with missing keys)
uv run pytest tests/

# Unit tests only — fast, no network, always green in CI
uv run pytest tests/ -m unit

# Smoke tests only — real LLM calls
uv run pytest tests/ -m smoke

# Specific pattern tests
uv run pytest tests/test_react_agent.py

# Verbose with stdout visible (good for LangSmith status)
uv run pytest tests/ -v -s
```

### Test marks

| Mark | When it runs | What it tests |
|------|-------------|---------------|
| `unit` | Always, no keys needed | Logic, routing, structure, mocks |
| `smoke` | When keys / Ollama present | Real LLM responses via invoke() |

---

## Using Patterns in Your Own Code

Every pattern follows the same two-function structure:

```python
# 1. Build the graph (once at startup)
graph = build_<pattern>(llm, tools, ...)

# 2. Run it (once per user request)
result = run_<pattern>(graph, user_input, thread_id="session-id")
```

Example with the ReAct agent:

```python
from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.react_agent import build_react_agent, run_react_agent
from langchain_core.tools import tool

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

llm    = get_llm("anthropic")
graph  = build_react_agent(llm, tools=[add])
answer = run_react_agent(graph, "What is 17 + 25?")
print(answer)
```

---

## LangSmith Tracing

Set these in your `.env` to enable automatic tracing of every LLM call:

```
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your-key
LANGCHAIN_PROJECT=agentic-patterns
```

Visit [smith.langchain.com](https://smith.langchain.com) to see traces.
No code changes needed — tracing is automatic via LangChain callbacks.

---

## Versions

| Package | Version |
|---------|---------|
| Python | >= 3.11 |
| langgraph | >= 0.3.0 |
| langchain-core | >= 0.3.0 |
| langchain-anthropic | >= 0.3.0 |
| langchain-openai | >= 0.3.0 |
| langchain-ollama | >= 0.2.0 |
| langsmith | >= 0.2.0 |