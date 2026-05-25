# run_example.py
from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.reflection_agent import build_reflect_agent, run_reflect_agent

# Step 1 — pick your provider
llm = get_llm("openai")                          # or "openai" or "ollama"

# Step 2 — build the agent once (do this at startup, not per request)
graph = build_reflect_agent(llm, max_iterations=3)

# Step 3 — run it with a task
result = run_reflect_agent(
    graph,
    task="Write a function that prints hello world",
    thread_id="my-session",
    verbose=True,           # prints each iteration's progress
)

# Step 4 — use the result
print("\n--- Final Code ---")
print(result.code)
print(f"\nPassed: {result.passed}  |  Iterations: {result.iterations}")
print(f"Execution output:\n{result.exec_output}")
