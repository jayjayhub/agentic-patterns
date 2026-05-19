# agentic-patterns

A personal learning project to build, study, and reuse agentic patterns
built on LangChain / LangGraph with LangSmith traceability.

## Project Structure

```
agentic-patterns/
├── main.py                  # entry point — run this to verify setup
├── pytest.ini               # test config: marks, discovery, default options
├── requirements.txt
├── .env.example             # copy to .env and fill in your keys
├── src/
│   ├── __init__.py
│   └── core/
│       ├── __init__.py
│       └── llm.py           # get_llm() factory — import this in every pattern
└── tests/
    ├── __init__.py
    └── test_llm.py          # unit + smoke tests for the LLM factory
```

Patterns will be added under `src/patterns/` as you build them:

```
src/
└── patterns/
    ├── react_agent.py       # planned
    ├── reflection_agent.py  # planned
    ├── plan_execute.py      # planned
    ├── multi_agent.py       # planned
    └── hitl_agent.py        # planned
```

## Patterns Roadmap

| # | Pattern | Status | Module |
|---|---------|--------|--------|
| 0 | LLM Factory (`get_llm`) | done | `src/core/llm.py` |
| 1 | Agent Loop (ReAct) | planned | `src/patterns/react_agent.py` |
| 2 | Reflection / Self-Critique | planned | `src/patterns/reflection_agent.py` |
| 3 | Plan and Execute | planned | `src/patterns/plan_execute.py` |
| 4 | Multi-Agent Orchestrator | planned | `src/patterns/multi_agent.py` |
| 5 | Human-in-the-Loop | planned | `src/patterns/hitl_agent.py` |

## Quick Start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy and fill in your keys
cp .env.example .env

# 4. Verify setup (checks all providers, prints a summary table)
python main.py

# 5. Test a specific provider
python main.py --provider anthropic
python main.py --provider ollama --model llama3.1
```

## Running Tests

```bash
# All tests (unit + smoke, skips providers with missing keys)
pytest tests/

# Unit tests only — fast, no network, always pass in CI
pytest tests/ -m unit

# Smoke tests only — real LLM calls
pytest tests/ -m smoke

# Verbose with print output visible (good for LangSmith status check)
pytest tests/ -v -s
```

### Test marks

| Mark | When it runs | What it tests |
|------|-------------|---------------|
| `unit` | Always, no keys needed | Factory logic, error messages, defaults |
| `smoke` | When keys / Ollama are present | Real LLM responses via invoke() |

## LangSmith Setup (optional but recommended)

LangSmith gives you a visual trace of every LLM call, token count, and latency.
The free tier is generous enough for personal projects.

1. Sign up at https://smith.langchain.com
2. Create a project named `agentic-patterns`
3. Copy your API key into `.env` as `LANGCHAIN_API_KEY`
4. Set `LANGCHAIN_TRACING_V2=true` in `.env`

Every `get_llm()` call will appear automatically in your dashboard with no code changes.

## Using get_llm() in a Pattern

```python
from src.core.llm import get_llm

# Default: local Ollama (free, private)
llm = get_llm()

# Anthropic Claude
llm = get_llm("anthropic")
llm = get_llm("anthropic", model="claude-haiku-4-5-20251001")  # cheaper/faster

# OpenAI
llm = get_llm("openai")
llm = get_llm("openai", model="gpt-4o-mini", temperature=0.7)

# All return a LangChain BaseChatModel — same interface everywhere
response = llm.invoke("Hello!")
print(response.content)
```