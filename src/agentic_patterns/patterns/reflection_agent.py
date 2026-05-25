"""
src/agentic_patterns/patterns/reflection_agent.py
==================================
Pattern 2: Reflection / Self-Critique Agent

VERSIONS USED
-------------
  langgraph       >= 0.3.0
  langchain-core  >= 0.3.0
  pydantic        >= 2.0.0   (bundled with langchain-core)
  Python          >= 3.11

STRUCTURED OUTPUT
-----------------
All LLM responses use llm.with_structured_output(PydanticModel) instead
of free-form text parsing. This relies on the provider's native tool-calling
under the hood and guarantees a validated Pydantic instance back — no JSON
parsing, no markdown fence cleanup, no _parse_json helper needed.

  structured_llm = llm.with_structured_output(GenerateResponse)
  result: GenerateResponse = structured_llm.invoke(messages)
  print(result.code)          # always a str, validated by Pydantic
  print(result.explanation)   # always a str, validated by Pydantic

Assumption: all models used with this pattern support tool calling.
Every provider in get_llm() (Anthropic, OpenAI, Ollama with llama3.1+)
meets this requirement.

WHY NOT PythonREPLTool FROM langchain_experimental?
-----------------------------------------------------
langchain_experimental pins langchain-core < 0.4, which breaks
LangGraph 1.x. We use a custom @tool wrapping subprocess instead.

GRAPH STRUCTURE
---------------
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
    NO  → [revise] → [generate]  (up to max_iterations)

PUBLIC API
----------
  build_reflect_agent(llm, max_iterations) -> CompiledStateGraph
  run_reflect_agent(graph, task, thread_id, verbose) -> ReflectionResult
  execute_python   (@tool, exported for reuse in other patterns)
"""

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from langchain_core.runnables import RunnableConfig


# ---------------------------------------------------------------------------
# Structured output schemas (Pydantic models)
# ---------------------------------------------------------------------------
# These replace the old _parse_json() helper entirely.
# with_structured_output() uses the provider's tool-calling API to guarantee
# the LLM response matches the schema — validated Pydantic instances, not strings.

class GenerateResponse(BaseModel):
    """Schema for the code generator and reviser LLM responses."""
    code: str = Field(description="Complete Python source code as a single string.")
    explanation: str = Field(description="2-3 sentence plain English description of the approach.")


class CritiqueResponse(BaseModel):
    """Schema for the code critic LLM response."""
    passed: bool = Field(description="True if score >= 8 and no critical issues.")
    score: int = Field(description="Quality score from 1 (worst) to 10 (best).", ge=1, le=10)
    issues: list[str] = Field(default_factory=list, description="Specific problems found in the code.")
    suggestions: list[str] = Field(default_factory=list, description="Concrete improvements to apply.")


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class ReflectionResult:
    """
    Final output of the reflection loop.

    Attributes:
        code:        Final Python source code.
        explanation: Generator's plain-English description.
        iterations:  Number of generate/critique cycles that ran.
        passed:      True if critique passed within max_iterations.
        exec_output: stdout from the final code execution.
        exec_error:  stderr if execution failed (empty string if success).
    """
    code: str
    explanation: str
    iterations: int
    passed: bool
    exec_output: str = ""
    exec_error: str = ""


# ---------------------------------------------------------------------------
# Python execution tool
# ---------------------------------------------------------------------------
# Exported so other patterns (e.g. Plan-and-Execute) can import and reuse it.

@tool
def execute_python(code: str) -> str:
    """
    Execute a Python code string in an isolated subprocess and return the output.

    Use this to run generated Python code and verify it works correctly.
    Captures stdout and stderr. If the code raises an exception, the error
    message is returned so the agent can fix the code.

    Args:
        code: Valid Python source code. Use print() to produce visible output.

    Returns:
        "SUCCESS:\\n<stdout>" on success, or "ERROR:\\n<traceback>" on failure.
    """
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(code)
        tmp_path = tmp.name

    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return f"SUCCESS:\n{result.stdout.strip() or '(no output)'}"
        return f"ERROR:\n{result.stderr.strip()}"
    except subprocess.TimeoutExpired:
        return "ERROR:\nExecution timed out (10s limit)."
    finally:
        Path(tmp_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

class ReflectionState(TypedDict):
    """
    Shared state flowing through every node in the reflection graph.

    messages accumulates via add_messages (same pattern as ReAct).
    All other fields are plain values overwritten by each node.
    """
    messages:    Annotated[list, add_messages]
    task:        str    # original task — updated by revise_node on each loop
    code:        str    # current generated code
    explanation: str    # generator's description of the current code
    critique:    str    # formatted critique string from critique_node
    exec_output: str    # stdout from last execution
    exec_error:  str    # stderr from last execution (empty if success)
    passed:      bool   # True when quality bar is met
    iterations:  int    # incremented by generate_node each cycle


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

_GENERATOR_SYSTEM = """
You are an expert Python developer. Write clean, correct, production-quality Python code.

Rules:
- Write idiomatic Python 3.11+
- Handle edge cases (empty input, None, type errors)
- Include a docstring on every function
- Add inline comments for non-obvious logic
- Include a __main__ block with 2-3 usage examples using print()
""".strip()

_CRITIC_SYSTEM = """
You are a senior Python code reviewer. Evaluate code strictly against this rubric:
  1. Correctness   — solves the stated task completely
  2. Edge cases    — handles None, empty input, type errors
  3. Readability   — clear names, docstrings, inline comments
  4. Pythonic      — idiomatic Python (comprehensions, f-strings, etc.)
  5. Runnable      — executes without errors

Set passed=True only if score >= 8 and there are no critical correctness or runtime issues.
""".strip()


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_reflect_agent(
    llm: BaseChatModel,
    max_iterations: int = 3,
) -> CompiledStateGraph:
    """
    Build and compile a Reflection / Self-Critique agent as a LangGraph StateGraph.

    Uses with_structured_output() on each LLM call so all responses are
    validated Pydantic instances — no JSON parsing or string cleanup needed.

    Args:
        llm:            Any LangChain BaseChatModel from get_llm().
                        Must support tool calling (bind_tools / structured output).
        max_iterations: Maximum generate/critique cycles before stopping.
                        Prevents infinite loops on hard or ambiguous tasks.

    Returns:
        A compiled LangGraph CompiledStateGraph ready for invoke() / stream().
    """

    # Pre-bind structured output variants for each LLM role.
    # Each call uses a different Pydantic schema so the LLM knows exactly
    # what fields to return. This is created once at build time, not per call.
    generator_llm = llm.with_structured_output(GenerateResponse)
    critic_llm    = llm.with_structured_output(CritiqueResponse)

    # ── Node: generate ────────────────────────────────────────────────────
    def generate_node(state: ReflectionState) -> dict:
        """
        Call the generator LLM to write (or revise) Python code.

        Returns a validated GenerateResponse Pydantic instance.
        On iteration 1 the task is the original user request.
        On subsequent iterations it is the enriched revision prompt
        built by revise_node (includes critique + execution error).
        """
        messages = [
            SystemMessage(content=_GENERATOR_SYSTEM),
            HumanMessage(content=state["task"]),
        ]
        response = generator_llm.invoke(messages)
        if not isinstance(response, GenerateResponse):
            raise ValueError(f"Expected GenerateResponse, got {type(response)}")

        return {
            "code":        response.code,
            "explanation": response.explanation,
            "iterations":  state.get("iterations", 0) + 1,
            "messages":    [AIMessage(content=f"[generate] {response.explanation}")],
        }

    # ── Node: critique ────────────────────────────────────────────────────
    def critique_node(state: ReflectionState) -> dict:
        """
        Call the critic LLM to review the current code.

        Always uses the ORIGINAL task for correctness evaluation.
        We extract it from the first HumanMessage in history so the
        critic judges against the spec, not the enriched revision prompt.

        Returns a validated CritiqueResponse Pydantic instance.
        """
        original_task = next(
            (m.content for m in state["messages"] if isinstance(m, HumanMessage)),
            state["task"],
        )
        prompt = (
            f"TASK:\n{original_task}\n\n"
            f"CODE:\n```python\n{state['code']}\n```\n\n"
            "Review the code against the rubric and return your critique."
        )
        messages = [
            SystemMessage(content=_CRITIC_SYSTEM),
            HumanMessage(content=prompt),
        ]
        response = critic_llm.invoke(messages)
        if not isinstance(response, CritiqueResponse):
            raise ValueError(f"Expected CritiqueResponse, got {type(response)}")

        critique_text = (
            f"Score: {response.score}/10 | Passed: {response.passed}\n"
            f"Issues: {response.issues}\n"
            f"Suggestions: {response.suggestions}"
        )
        return {
            "critique": critique_text,
            "passed":   response.passed,
            "messages": [AIMessage(content=f"[critique] {critique_text}")],
        }

    # ── Node: execute ─────────────────────────────────────────────────────
    def execute_node(state: ReflectionState) -> dict:
        """
        Run the current code using the execute_python tool.

        If execution fails, overrides passed=False even if the critic
        gave a high score. Runtime truth beats LLM opinion.
        """
        result: str = execute_python.invoke({"code": state["code"]})
        success = result.startswith("SUCCESS:")
        output  = result[len("SUCCESS:"):].strip() if success else ""
        error   = result[len("ERROR:"):].strip()   if not success else ""

        return {
            "exec_output": output,
            "exec_error":  error,
            "passed":      state["passed"] and success,
            "messages":    [AIMessage(content=f"[execute] {result[:200]}")],
        }

    # ── Node: revise ──────────────────────────────────────────────────────
    def revise_node(state: ReflectionState) -> dict:
        """
        Build an enriched revision prompt from the critique and execution error.

        Updates state["task"] so generate_node uses it on the next iteration.
        Includes the original task, previous code, critique, and any runtime
        error so the LLM has full context for a targeted improvement.
        """
        # Pull original task from the first HumanMessage, not the current
        # state["task"] which may already be a previous revision prompt
        original_task = next(
            (m.content for m in state["messages"] if isinstance(m, HumanMessage)),
            state["task"],
        )
        revision_prompt = (
            f"ORIGINAL TASK:\n{original_task}\n\n"
            f"PREVIOUS CODE (iteration {state['iterations']}):\n"
            f"```python\n{state['code']}\n```\n\n"
            f"CRITIQUE:\n{state['critique']}\n"
        )
        if state.get("exec_error"):
            revision_prompt += f"\nEXECUTION ERROR:\n{state['exec_error']}\n"
        revision_prompt += (
            "\nRewrite the code applying every suggestion and fixing every issue listed above."
        )
        return {"task": revision_prompt}

    # ── Routing ───────────────────────────────────────────────────────────
    def should_continue(state: ReflectionState) -> Literal["revise", "__end__"]:
        """
        After execute_node: end if passed, or revise if not (up to max_iterations).
        """
        if state["passed"]:
            return "__end__"
        if state.get("iterations", 0) >= max_iterations:
            return "__end__"
        return "revise"

    # ── Assemble graph ────────────────────────────────────────────────────
    graph = StateGraph(ReflectionState)

    graph.add_node("generate", generate_node)
    graph.add_node("critique", critique_node)
    graph.add_node("execute",  execute_node)
    graph.add_node("revise",   revise_node)

    graph.add_edge(START,      "generate")
    graph.add_edge("generate", "critique")
    graph.add_edge("critique", "execute")
    graph.add_conditional_edges(
        "execute",
        should_continue,
        {"revise": "revise", "__end__": END},
    )
    graph.add_edge("revise", "generate")

    return graph.compile(checkpointer=MemorySaver())


# ---------------------------------------------------------------------------
# Runner helper
# ---------------------------------------------------------------------------

def run_reflect_agent(
    graph: CompiledStateGraph,
    task: str,
    thread_id: str = "default",
    verbose: bool = False,
) -> ReflectionResult:
    """
    Run the reflection agent for a code generation task.

    Args:
        graph:     Compiled graph from build_reflect_agent().
        task:      Plain English description of the Python code to write.
        thread_id: Conversation thread for MemorySaver checkpointing.
        verbose:   If True, prints each node's progress to stdout.

    Returns:
        ReflectionResult with final code, explanation, and metadata.
    """
    config :RunnableConfig = {"configurable": {"thread_id": thread_id}}
    initial_state: ReflectionState = {
        "messages":    [HumanMessage(content=task)],
        "task":        task,
        "code":        "",
        "explanation": "",
        "critique":    "",
        "exec_output": "",
        "exec_error":  "",
        "passed":      False,
        "iterations":  0,
    }

    if verbose:
        print(f"\n{'='*60}\nTask: {task}\n{'='*60}")

    try:
        for step in graph.stream(initial_state, config=config, stream_mode="updates"):
            if verbose:
                for node_name, node_output in step.items():
                    itr = node_output.get("iterations", "")
                    if node_name == "generate":
                        print(f"\n[Iter {itr}] Generate: {node_output.get('explanation','')[:100]}")
                    elif node_name == "critique":
                        print(f"[Iter {itr}] Critique: {node_output.get('critique','')[:120]}")
                    elif node_name == "execute":
                        status = "PASS" if node_output.get("passed") else "FAIL"
                        err = node_output.get("exec_error", "")
                        out = node_output.get("exec_output", "")
                        print(f"[Iter {itr}] Execute:  {status}")
                        if out:
                            print(f"           Output:  {out[:80]}")
                        if err:
                            print(f"           Error:   {err[:80]}")
    except Exception as e:
        if verbose:
            print(f"Stream error: {e}")

    state = graph.get_state(config).values
    return ReflectionResult(
        code=state.get("code", ""),
        explanation=state.get("explanation", ""),
        iterations=state.get("iterations", 0),
        passed=state.get("passed", False),
        exec_output=state.get("exec_output", ""),
        exec_error=state.get("exec_error", ""),
    )