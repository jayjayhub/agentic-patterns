from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.react_agent import build_react_agent, run_react_agent
from langchain_core.tools import tool

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

llm    = get_llm("ollama")
graph  = build_react_agent(llm, tools=[add])
answer = run_react_agent(graph, "What is 17 + 25?")
print(answer)