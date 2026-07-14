# Pattern 8: Skill Library Agent (Dynamic Tool Selection)

## Versions

| Package | Version |
|---------|---------|
| `langgraph` | >= 0.3.0 |
| `langchain-core` | >= 0.3.0 |
| `pydantic` | >= 2.0.0 |
| Python | >= 3.11 |

> Optional for semantic selection: `langchain-openai` or any embedding package.

---

## What Is the Skill Library Pattern?

An agent that manages a large collection of tools and **dynamically selects
the most relevant subset before each run**, rather than loading all tools
into every LLM call.

This solves a real production problem:

| Problem | Impact |
|---------|--------|
| LLMs have context window limits | 100+ tools won't fit |
| Too many tools confuse the model | Routing accuracy drops |
| Not all tools are relevant to every query | Wasted tokens |

The pattern adds a **selection step** before the standard ReAct loop:

```
user query
    |
[selector]  picks top-K relevant tools from the full library
    |
[agent]     runs ReAct with only the selected tools
    |
[tools]     executes selected tool calls
    |
[END]
```

---

## Selection Strategies

### Semantic (default when embeddings are configured)

Embeds the query and each tool's `search_text()` (name + description +
category + tags), then retrieves top-K by cosine similarity.

Uses `InMemoryVectorStore` from `langchain-core` — no external database.

```python
library = SkillLibrary(embeddings=OpenAIEmbeddings())
library.register_many([...])
library.build_index()   # call once after registration
```

**Pros:** Fast, cheap, scales to hundreds of tools.
**Cons:** Requires an embedding model (API key or local model).

### LLM Fallback (when no embeddings are configured)

Sends all tool descriptions to the LLM and asks it to select the top-K
most relevant ones using structured output.

```python
library = SkillLibrary()   # no embeddings
library.register_many([...])
# No build_index() needed
```

**Pros:** Works out of the box, more accurate for nuanced queries.
**Cons:** Extra LLM call per query, context limit scales with tool count.

### Strategy resolution

| `strategy=` | Behaviour |
|------------|----------|
| `"auto"` (default) | Semantic if index built, else LLM |
| `"semantic"` | Always semantic (requires index) |
| `"llm"` | Always LLM-based |

---

## How This Differs from Other Patterns

| Pattern | Tools | Selection | Loop |
|---------|-------|-----------|------|
| ReAct | All tools, every call | None — LLM picks at runtime | Yes |
| Router | Fixed handlers | One classify call | No |
| Multi-Agent | Fixed per specialist | Supervisor routing | Yes |
| **Skill Library** | Large library | Select top-K first | Yes |

---

## Implementation

**File:** `src/agentic_patterns/patterns/skill_library_agent.py`

### Public API

```python
build_skill_agent(llm, library, top_k, strategy, system_prompt) -> CompiledStateGraph
run_skill_agent(graph, library, user_input, thread_id)          -> SkillAgentResult
SkillLibrary   # manages tool collection + selection
Skill          # wraps BaseTool with category, tags, always_include
```

### Skill

```python
@dataclass
class Skill:
    tool:           BaseTool       # any @tool-decorated function
    category:       str = "general"
    tags:           list[str] = [] # extra keywords for semantic search
    always_include: bool = False   # always selected regardless of query
```

### SkillLibrary

```python
library = SkillLibrary(embeddings=None)
library.register(skill)             # add one skill
library.register_many([s1, s2])     # add multiple
library.build_index()               # build vector index (semantic mode)
library.select(query, top_k, llm)   # select relevant tools
library.describe()                  # formatted summary of all skills
```

### SkillAgentResult

```python
@dataclass
class SkillAgentResult:
    user_input:     str
    response:       str
    selected_tools: list[str]   # tools picked by selector
    tools_used:     list[str]   # tools actually called
    selection_info: str         # strategy + reasoning
    total_skills:   int         # total in library
```

---

## How to Use This Pattern

### Step 1 — Build your skill library

```python
from langchain_core.tools import tool
from agentic_patterns.patterns.skill_library_agent import Skill, SkillLibrary

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email to the given address."""
    ...

library = SkillLibrary()
library.register_many([
    Skill(add,        category="math",  tags=["arithmetic"]),
    Skill(send_email, category="email", tags=["send", "notification"]),
    # ... add many more
])
```

### Step 2 — (Optional) Build semantic index

```python
from langchain_openai import OpenAIEmbeddings

library = SkillLibrary(embeddings=OpenAIEmbeddings())
library.register_many([...])
library.build_index()   # call once after registering all skills
```

### Step 3 — Build and run the agent

```python
from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.skill_library_agent import (
    build_skill_agent, run_skill_agent
)

llm   = get_llm("anthropic")
graph = build_skill_agent(llm, library, top_k=5, strategy="auto")

result = run_skill_agent(graph, library, "What is 17 + 25?")
print(result.response)
print(f"Selected: {result.selected_tools}")   # ["add"]
print(f"Used:     {result.tools_used}")        # ["add"]
print(f"Library:  {result.total_skills} tools total")
```

### Step 4 — Use `always_include` for essential utilities

```python
library.register(Skill(
    calculator_tool,
    category="math",
    always_include=True,   # always selected, regardless of query
))
```

---

## Runnable Example

**File:** `examples/patterns/skill_library_example.py`

10 tools across 4 categories. Each query selects a different subset.

```bash
# LLM selection (default, no embedding key)
uv run python examples/patterns/skill_library_example.py

# Semantic selection (requires OPENAI_API_KEY)
uv run python examples/patterns/skill_library_example.py --strategy semantic

# Compare both strategies side by side
uv run python examples/patterns/skill_library_example.py --compare

# Interactive
uv run python examples/patterns/skill_library_example.py --interactive

# Different provider
uv run python examples/patterns/skill_library_example.py --provider openai
```

---

## When to Use Skill Library

| Use case | Skill Library? |
|----------|---------------|
| 20+ tools, context window a concern | Yes |
| Different queries need different tool subsets | Yes |
| You want tool routing to be data-driven, not hardcoded | Yes |
| 5 or fewer tools | No — use ReAct directly |
| Fixed intents with one handler each | No — use Router |
| Tools come from external MCP servers | No — use MCP Agent |

---

## Running the Tests

```bash
uv run pytest tests/test_skill_library_agent.py -m unit    # fast, no LLM
uv run pytest tests/test_skill_library_agent.py -m smoke   # real LLM
uv run pytest tests/test_skill_library_agent.py
```

### What is tested

| Test class | Mark | What it covers |
|------------|------|----------------|
| `TestSkillDataclass` | unit | Skill fields, search_text, always_include |
| `TestSkillLibraryRegistration` | unit | register, register_many, chaining, all_tools |
| `TestSkillLibraryLlmSelection` | unit | LLM selection, always_include, auto fallback |
| `TestSkillLibrarySemanticSelection` | unit | build_index, semantic_select, index invalidation |
| `TestBuildSkillAgent` | unit | Graph compiles, 3 nodes present, top_k |
| `TestRunSkillAgent` | unit | Returns SkillAgentResult, total_skills correct |
| `TestSkillAgentAnthropicSmoke` | smoke | Math/text selection, semantic with OpenAI |
| *(Ollama smoke pending)* | smoke | — |

---

## References

- [LangChain InMemoryVectorStore](https://python.langchain.com/api_reference/core/vectorstores/langchain_core.vectorstores.in_memory.InMemoryVectorStore.html)
- [LangChain Embeddings](https://python.langchain.com/docs/integrations/text_embedding/)
- [LangGraph StateGraph](https://langchain-ai.github.io/langgraph/reference/graphs/)
- [Pattern 1: ReAct Agent](01-react-agent.md)
- [Pattern 6: Router / Dispatcher](06-router-agent.md)
- [Pattern 7: MCP Agent](07-mcp-agent.md)