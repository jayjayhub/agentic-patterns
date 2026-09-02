"""
src/agentic_patterns/patterns/plan_execute_agent.py
====================================
Pattern 3: Plan-and-Execute Agent (with Replanning on Failure)

VERSIONS USED
-------------
  langgraph       >= 0.3.0
  langchain-core  >= 0.3.0
  pydantic        >= 2.0.0
  Python          >= 3.11

WHAT IS PLAN-AND-EXECUTE?
--------------------------
A two-role architecture that separates thinking from doing:

  PLANNER   — strategic LLM: decomposes the goal into ordered steps
  EXECUTOR  — tactical LLM: runs one step at a time using tools
  REPLANNER — strategic LLM: reviews completed steps, either:
                a) updates the remaining plan, or
                b) declares the task complete with a final answer

Unlike ReAct (where the LLM both reasons and acts in one loop),
Plan-and-Execute makes planning an explicit, auditable first-class
step. The executor never sees the full goal — only the current step.

REPLANNING ON FAILURE
---------------------
After each executor step, the replanner receives:
  - The original goal
  - All completed steps and their outputs
  - The remaining plan

If a step failed or produced unexpected results, the replanner can
rewrite the remaining steps. If everything looks complete, it returns
a final answer instead of more steps.

This is more resilient than a static plan (which would blindly continue
after a failure) but simpler than full dynamic planning (where every
step triggers a full replan regardless of outcome).

HOW THIS DIFFERS FROM react_agent.py AND reflection_agent.py
--------------------------------------------------------------
  react_agent.py        — LLM decides tools on the fly (emergent loop)
  reflection_agent.py   — directed pipeline to improve output quality
  plan_execute_agent.py — separates planning from execution explicitly

REUSABILITY
-----------
  execute_python from reflection_agent.py is imported and reused here.
  No duplication of the subprocess tool.

GRAPH STRUCTURE
---------------
  [START]
     |
  [planner]              creates initial step list
     |
  [executor]  <──────────────────────────┐
     |                                   │
  [replanner]                            │
     |                                   │
  steps remaining? ──── YES ─────────────┘
  NO (final answer)
     |
  [END]

PUBLIC API
----------
  build_plan_execute_agent(llm, tools, max_replans) -> CompiledStateGraph
  run_plan_execute_agent(graph, goal, thread_id, verbose) -> PlanExecuteResult
"""

from dataclasses import dataclass, field
from typing import Annotated, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

# Reuse execute_python from reflection_agent — no duplication
from agentic_patterns.patterns.reflection_agent import execute_python


# ---------------------------------------------------------------------------
# Structured output schemas
# ---------------------------------------------------------------------------

class Plan(BaseModel):
    """Ordered list of steps to accomplish a goal."""
    steps: list[str] = Field(
        description="Ordered list of steps to complete. Each step is a self-contained action."
    )


class StepResult(BaseModel):
    """Result of executing a single plan step."""
    step: str = Field(description="The step that was executed.")
    output: str = Field(description="The output or result of executing this step.")
    success: bool = Field(description="True if the step completed successfully.")


class ReplanDecision(BaseModel):
    """
    Replanner decision after reviewing completed steps.

    Either provides remaining steps to continue, or a final answer
    if the goal has been fully achieved.
    """
    is_complete: bool = Field(
        description="True if the goal is fully achieved and no more steps are needed."
    )
    remaining_steps: list[str] = Field(
        default_factory=list,
        description="Updated remaining steps. Empty if is_complete=True.",
    )
    final_answer: str = Field(
        default="",
        description="Final answer to return to the user. Only set when is_complete=True.",
    )


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PlanExecuteResult:
    """
    Final output of the plan-and-execute loop.

    Attributes:
        goal:           The original goal passed by the user.
        initial_plan:   Steps generated by the planner at the start.
        completed_steps: List of StepResult for each executed step.
        final_answer:   The replanner's final answer when complete.
        replans:        Number of times the replanner updated the plan.
        success:        True if the task completed within max_replans.
    """
    goal: str
    initial_plan: list[str]
    completed_steps: list[StepResult] = field(default_factory=list)
    final_answer: str = ""
    replans: int = 0
    success: bool = False


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

class PlanExecuteState(TypedDict):
    """
    Shared state flowing through every node in the plan-execute graph.

    messages:        Full conversation history via add_messages reducer.
    goal:            Original user goal. Never changes.
    plan:            Current ordered list of remaining steps.
    initial_plan:    The first plan produced. Stored for the result summary.
    completed_steps: Accumulated list of StepResult dicts (serialisable).
    current_step:    The step currently being executed.
    final_answer:    Set by replanner when is_complete=True.
    replans:         Counter incremented each time replanner updates the plan.
    """
    messages:        Annotated[list, add_messages]
    goal:            str
    plan:            list[str]
    initial_plan:    list[str]
    completed_steps: list[dict]   # StepResult serialised as dict for TypedDict compat
    current_step:    str
    final_answer:    str
    replans:         int


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

_PLANNER_SYSTEM = """
You are a strategic planner. Given a goal, break it down into a clear ordered list of steps.

Rules:
- Each step must be a single, self-contained action
- Steps must be ordered so each one builds on the previous
- Be specific — vague steps like "do research" are not acceptable
- Aim for 3-7 steps. Do not over-engineer simple tasks.
""".strip()

_EXECUTOR_SYSTEM = """
You are a precise executor. You are given one specific step to complete.
Use the available tools to complete the step and report the result clearly.
Do not attempt other steps — focus only on the step given.
""".strip()

_REPLANNER_SYSTEM = """
You are a strategic replanner. Review the completed steps and decide what to do next.

You will receive:
  - The original goal
  - Steps completed so far and their outputs
  - The remaining planned steps

Decide:
  - If the goal is fully achieved: set is_complete=True and write a final_answer.
  - If steps remain or previous steps failed: set is_complete=False and provide
    updated remaining_steps (you may rewrite them based on what you learned).
""".strip()


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_plan_execute_agent(
    llm: BaseChatModel,
    tools: list[BaseTool] | None = None,
    max_replans: int = 3,
) -> CompiledStateGraph:
    """
    Build and compile a Plan-and-Execute agent as a LangGraph StateGraph.

    Uses with_structured_output() for all LLM roles (planner, replanner).
    The executor uses bind_tools() so it can call tools freely within a step.

    Args:
        llm:         Any LangChain BaseChatModel from get_llm().
                     Must support tool calling.
        tools:       List of @tool-decorated functions available to the executor.
                     Defaults to [execute_python] if None.
        max_replans: Maximum number of times the replanner may update the plan.
                     Acts as a circuit breaker to prevent infinite loops.

    Returns:
        A compiled LangGraph CompiledStateGraph.
    """
    resolved_tools: list[BaseTool] = tools if tools is not None else [execute_python]

    # method="function_calling" is required for OpenAI when Pydantic models
    # use default_factory fields (strict mode doesn't support them), and it's
    # also the most reliable path for Ollama models — the default json_schema
    # mode relies on constrained decoding that some Ollama models/quantizations
    # silently ignore, returning free-form text instead of the requested schema.
    planner_llm  = llm.with_structured_output(Plan, method="function_calling")
    replanner_llm = llm.with_structured_output(ReplanDecision, method="function_calling")

    # Executor uses bind_tools so it can call tools within a single step
    executor_llm  = llm.bind_tools(resolved_tools)
    tool_node     = ToolNode(resolved_tools)

    # ── Node: planner ─────────────────────────────────────────────────────
    def planner_node(state: PlanExecuteState) -> dict:
        """
        Decompose the goal into an ordered list of steps.
        Only runs once at the start — replanning is handled by replanner_node.
        """
        messages = [
            SystemMessage(content=_PLANNER_SYSTEM),
            HumanMessage(content=f"Goal: {state['goal']}"),
        ]
        response = planner_llm.invoke(messages)
        if not isinstance(response, Plan):
            raise ValueError("Planner LLM did not return a valid Plan")

        return {
            "plan":         response.steps,
            "initial_plan": response.steps,
            "messages":     [AIMessage(content=f"[planner] {len(response.steps)} steps: {response.steps}")],
        }

    # ── Node: executor ────────────────────────────────────────────────────
    def executor_node(state: PlanExecuteState) -> dict:
        """
        Execute the first remaining step in the plan.

        Pops the first step from plan, runs the executor LLM (with tools),
        and appends the result to completed_steps.
        """
        if not state["plan"]:
            return {}

        current_step = state["plan"][0]
        remaining    = state["plan"][1:]

        prompt = (
            f"GOAL (for context only): {state['goal']}\n\n"
            f"YOUR TASK (do this and only this): {current_step}"
        )
        messages = [
            SystemMessage(content=_EXECUTOR_SYSTEM),
            HumanMessage(content=prompt),
        ]

        # Run executor loop: LLM may call tools before producing final answer
        response = executor_llm.invoke(messages)
        step_output = ""
        step_success = True

        # If the LLM called tools, execute them and get the final text answer
        if hasattr(response, "tool_calls") and response.tool_calls:
            tool_result_messages: list[AIMessage | ToolMessage | HumanMessage] = [response]
            all_outputs: list[str] = []
            for tc in response.tool_calls:
                fn = next((t for t in resolved_tools if t.name == tc["name"]), None)
                if fn:
                    try:
                        tool_output = fn.invoke(tc["args"])
                        output_str = str(tool_output)
                        all_outputs.append(output_str)
                        if output_str.startswith("ERROR:"):
                            step_success = False
                    except Exception as e:
                        output_str = f"ERROR: {e}"
                        all_outputs.append(output_str)
                        step_success = False
                else:
                    output_str = f"ERROR: Unknown tool '{tc['name']}'"
                    all_outputs.append(output_str)
                    step_success = False
                # Append ToolMessage with matching tool_call_id (required by OpenAI)
                tool_result_messages.append(
                    ToolMessage(content=output_str, tool_call_id=tc["id"])
                )
            step_output = "\n".join(all_outputs)
            # Follow up call to get natural language summary of the tool results
            tool_result_messages.append(
                HumanMessage(content="Summarise what was done.")
            )
            follow_up = executor_llm.invoke(
                [SystemMessage(content=_EXECUTOR_SYSTEM)] + tool_result_messages
            )
            step_output = getattr(follow_up, "content", step_output)
        else:
            step_output = getattr(response, "content", str(response))

        completed = list(state.get("completed_steps", []))
        completed.append({
            "step":    current_step,
            "output":  step_output,
            "success": step_success,
        })

        return {
            "plan":            remaining,
            "current_step":    current_step,
            "completed_steps": completed,
            "messages":        [AIMessage(content=f"[executor] {current_step}: {str(step_output)[:200]}")],
        }

    # ── Node: replanner ───────────────────────────────────────────────────
    def replanner_node(state: PlanExecuteState) -> dict:
        """
        Review completed steps and decide whether to finish or continue.

        Receives full context: goal, completed steps + outputs, remaining plan.
        Returns either a final answer (is_complete=True) or updated remaining steps.
        """
        completed_summary = "\n".join(
            f"  Step {i+1}: {s['step']}\n  Result: {s['output']}\n  Success: {s['success']}"
            for i, s in enumerate(state.get("completed_steps", []))
        )
        remaining_summary = "\n".join(
            f"  - {s}" for s in state.get("plan", [])
        ) or "  (none)"

        prompt = (
            f"ORIGINAL GOAL:\n{state['goal']}\n\n"
            f"COMPLETED STEPS:\n{completed_summary or '  (none yet)'}\n\n"
            f"REMAINING PLANNED STEPS:\n{remaining_summary}\n\n"
            "Review the above and decide: is the goal complete, or should we continue?"
        )
        messages = [
            SystemMessage(content=_REPLANNER_SYSTEM),
            HumanMessage(content=prompt),
        ]
        response = replanner_llm.invoke(messages)
        if not isinstance(response, ReplanDecision):
            raise ValueError("Replanner LLM did not return a valid ReplanDecision")

        updates: dict = {
            "replans":  state.get("replans", 0) + 1,
            "messages": [AIMessage(content=f"[replanner] complete={response.is_complete}")],
        }

        if response.is_complete:
            updates["final_answer"] = response.final_answer
        else:
            updates["plan"] = response.remaining_steps

        return updates

    # ── Routing ───────────────────────────────────────────────────────────
    def should_continue(state: PlanExecuteState) -> Literal["executor", "__end__"]:
        """
        After replanner: end if task complete or circuit breaker hit.
        Otherwise send the next step to executor.
        """
        if state.get("final_answer"):
            return "__end__"
        if state.get("replans", 0) >= max_replans:
            return "__end__"
        if not state.get("plan"):
            return "__end__"
        return "executor"

    # ── Assemble graph ────────────────────────────────────────────────────
    graph = StateGraph(PlanExecuteState)

    graph.add_node("planner",   planner_node)
    graph.add_node("executor",  executor_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START,      "planner")
    graph.add_edge("planner",  "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges(
        "replanner",
        should_continue,
        {"executor": "executor", "__end__": END},
    )

    return graph.compile(checkpointer=MemorySaver())


# ---------------------------------------------------------------------------
# Runner helper
# ---------------------------------------------------------------------------

def run_plan_execute_agent(
    graph: CompiledStateGraph,
    goal: str,
    thread_id: str = "default",
    verbose: bool = False,
) -> PlanExecuteResult:
    """
    Run the plan-and-execute agent for a given goal.

    Args:
        graph:     Compiled graph from build_plan_execute_agent().
        goal:      Plain English description of the task to accomplish.
        thread_id: Conversation thread for MemorySaver checkpointing.
        verbose:   If True, prints each node's progress to stdout.

    Returns:
        PlanExecuteResult with plan, completed steps, and final answer.
    """
    config : RunnableConfig = {"configurable": {"thread_id": thread_id}}
    initial_state: PlanExecuteState = {
        "messages":        [HumanMessage(content=goal)],
        "goal":            goal,
        "plan":            [],
        "initial_plan":    [],
        "completed_steps": [],
        "current_step":    "",
        "final_answer":    "",
        "replans":         0,
    }

    if verbose:
        print(f"\n{'='*60}\nGoal: {goal}\n{'='*60}")

    for step in graph.stream(initial_state, config=config, stream_mode="updates"):
        if verbose:
            for node_name, node_output in step.items():
                if node_name == "planner":
                    plan = node_output.get("plan", [])
                    print(f"\n[Planner] {len(plan)} steps:")
                    for i, s in enumerate(plan, 1):
                        print(f"  {i}. {s}")
                elif node_name == "executor":
                    current = node_output.get("current_step", "")
                    remaining = len(node_output.get("plan", []))
                    print(f"\n[Executor] Running: {current}")
                    print(f"           Remaining after this: {remaining} step(s)")
                elif node_name == "replanner":
                    complete = bool(node_output.get("final_answer"))
                    replans  = node_output.get("replans", "")
                    print(f"\n[Replanner #{replans}] Complete: {complete}")
                    if complete:
                        answer = node_output.get("final_answer", "")
                        print(f"  Answer: {answer[:120]}")
                    else:
                        remaining = node_output.get("plan", [])
                        print(f"  Updated plan ({len(remaining)} steps remaining)")

    state = graph.get_state(config).values

    completed = [
        StepResult(
            step=s["step"],
            output=s["output"],
            success=s["success"],
        )
        for s in state.get("completed_steps", [])
    ]

    return PlanExecuteResult(
        goal=goal,
        initial_plan=state.get("initial_plan", []),
        completed_steps=completed,
        final_answer=state.get("final_answer", ""),
        replans=state.get("replans", 0),
        success=bool(state.get("final_answer")),
    )