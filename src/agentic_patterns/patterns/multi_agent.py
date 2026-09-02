"""
src/agentic_patterns/patterns/multi_agent.py
=============================================
Pattern 4: Multi-Agent Orchestrator (Supervisor + Specialists)

VERSIONS USED
-------------
  langgraph       >= 0.3.0
  langchain-core  >= 0.3.0
  pydantic        >= 2.0.0
  Python          >= 3.11

WHAT IS THE MULTI-AGENT PATTERN?
----------------------------------
A supervisor agent receives the user request, dynamically decides which
specialist agent to delegate to, collects the result, and decides whether
to route to another specialist or return a final answer.

  SUPERVISOR  — reads the task, routes to the right specialist using
                structured output (with_structured_output). Routing is
                its only job — it never executes tasks itself.
  SPECIALISTS — focused ReAct agents, each with their own tools and
                system prompt. They only handle tasks delegated to them.

This differs from Plan-and-Execute where a planner lays out all steps
upfront. Here the supervisor decides ONE step at a time, observes the
specialist's output, then decides what to do next — enabling true dynamic
routing that adapts to intermediate results.

SPECIALISTS INCLUDED
---------------------
  CodeAgent     — writes and executes Python code (reuses execute_python)
  MathAgent     — solves quantitative problems via code execution
  ResearchAgent — answers knowledge questions without tools

SUPERVISOR ROUTING
-------------------
The supervisor uses with_structured_output(RoutingDecision) to return:
  - next_agent: which specialist to call ("code", "math", "research", "DONE")
  - instruction: the specific sub-task to hand off to that specialist
  - final_answer: populated only when next_agent == "DONE"

"DONE" is a sentinel value that tells the graph to end the loop and
return the final answer to the user.

WHY BUILD FROM SCRATCH INSTEAD OF create_supervisor()?
--------------------------------------------------------
langgraph-supervisor is a third-party package that wraps StateGraph.
Building directly on StateGraph:
  - Zero extra dependencies
  - Every routing decision is explicit and traceable in LangSmith
  - Consistent with the pattern used across this project

PRODUCTION TIP: MODEL TIERING
-------------------------------
Use a capable model for the supervisor (routing accuracy is critical)
and a cheaper/faster model for specialists (they only execute one task):

  supervisor_llm = get_llm("anthropic", model="claude-sonnet-4-6")
  worker_llm     = get_llm("anthropic", model="claude-haiku-4-5-20251001")

GRAPH STRUCTURE
---------------
  [START]
     |
  [supervisor]  <─────────────────────────────────────┐
     |                                                 │
  next_agent?                                          │
  "code"     → [code_agent]     → result appended ────┘
  "math"     → [math_agent]     → result appended ────┘
  "research" → [research_agent] → result appended ────┘
  "DONE"     → [END]

PUBLIC API
----------
  build_multi_agent(supervisor_llm, worker_llm, max_iterations) -> CompiledStateGraph
  run_multi_agent(graph, task, thread_id, verbose) -> MultiAgentResult
"""

import operator
from dataclasses import dataclass, field
from typing import Annotated, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from agentic_patterns.patterns.reflection_agent import execute_python


# ---------------------------------------------------------------------------
# Structured output schema — supervisor routing decision
# ---------------------------------------------------------------------------

AGENT_NAMES = Literal["code", "math", "research", "DONE"]

class RoutingDecision(BaseModel):
    """
    The supervisor's decision after reading the task or a specialist's output.

    next_agent:   Which specialist to call next, or "DONE" to end the loop.
    instruction:  The specific sub-task to hand off. Empty when next_agent="DONE".
    final_answer: The consolidated answer for the user. Only set when DONE.
    reasoning:    Brief explanation of why this routing decision was made.
                  Useful for LangSmith traces and debugging.
    """
    next_agent:   AGENT_NAMES = Field(
        description='Specialist to delegate to: "code", "math", "research", or "DONE".'
    )
    instruction:  str = Field(
        default="",
        description="Specific sub-task instruction for the chosen specialist.",
    )
    final_answer: str = Field(
        default="",
        description="Consolidated final answer for the user. Only set when next_agent=DONE.",
    )
    reasoning:    str = Field(
        default="",
        description="One sentence explaining the routing decision.",
    )


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class AgentCall:
    """Record of a single specialist invocation."""
    agent:       str   # which specialist was called
    instruction: str   # what it was asked to do
    output:      str   # what it returned
    success:     bool  # True if no error in output


@dataclass
class MultiAgentResult:
    """
    Final output of the multi-agent orchestration loop.

    Attributes:
        task:         The original user task.
        final_answer: Supervisor's consolidated answer.
        agent_calls:  Ordered list of all specialist invocations.
        iterations:   Number of supervisor routing cycles.
        success:      True if final_answer was produced within max_iterations.
    """
    task:         str
    final_answer: str = ""
    agent_calls:  list[AgentCall] = field(default_factory=list)
    iterations:   int = 0
    success:      bool = False


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

class MultiAgentState(TypedDict):
    """
    Shared state flowing through every node in the multi-agent graph.

    messages:     Full conversation history via add_messages reducer.
    task:         Original user task. Never changes.
    agent_calls:  Accumulated list of AgentCall dicts (serialisable).
    final_answer: Set by supervisor when next_agent="DONE".
    iterations:   Supervisor routing cycle counter.
    """
    messages:     Annotated[list[AIMessage | HumanMessage | SystemMessage | ToolMessage], operator.add]
    task:         str
    agent_calls:  list[dict]
    final_answer: str
    iterations:   int


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

_SUPERVISOR_SYSTEM = """
You are an orchestrator managing three specialist agents:

  code     — writes and executes Python code. Use for: coding tasks,
             algorithms, data processing, anything that needs code execution.
  math     — solves quantitative and mathematical problems using code.
             Use for: calculations, statistics, numerical analysis.
  research — answers knowledge and factual questions from its training data.
             Use for: explanations, definitions, comparisons, background info.

Your job:
1. Read the user task and the results of any specialists already called.
2. Decide which specialist to call next and write a clear instruction for them.
3. Once the task is fully resolved, set next_agent="DONE" and write final_answer.

Rules:
- Delegate one specialist at a time.
- Write specific, self-contained instructions — the specialist has no prior context.
- You may call the same specialist more than once if needed.
- Do NOT attempt to execute tasks yourself. Delegate everything.
- Set next_agent="DONE" only when the user's full task is answered.
""".strip()

_CODE_SYSTEM = """
You are a Python coding specialist. Write clean, correct Python code and execute it.
Always use the execute_python tool to run your code and show the output.
Handle edge cases. Include print() statements so results are visible.
""".strip()

_MATH_SYSTEM = """
You are a mathematics specialist. Solve quantitative problems by writing
and executing Python code. Show all calculations clearly with print() statements.
Always verify your answer by re-reading the problem after computing.
""".strip()

_RESEARCH_SYSTEM = """
You are a research specialist with broad knowledge. Answer factual and conceptual
questions clearly and concisely. Structure your answer with key points.
You do not have tools — answer from your training knowledge.
""".strip()


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_multi_agent(
    supervisor_llm: BaseChatModel,
    worker_llm:     BaseChatModel | None = None,
    max_iterations: int = 6,
) -> CompiledStateGraph:
    """
    Build and compile a Multi-Agent Orchestrator as a LangGraph StateGraph.

    Args:
        supervisor_llm: LLM for the supervisor (routing decisions).
                        Use a capable model — routing accuracy matters most.
        worker_llm:     LLM for all specialist agents. Defaults to supervisor_llm
                        if not provided. In production, use a cheaper/faster model.
        max_iterations: Maximum supervisor routing cycles (circuit breaker).
                        Each cycle = one supervisor call + one specialist call.

    Returns:
        A compiled LangGraph CompiledStateGraph.

    PRODUCTION TIP:
        supervisor_llm = get_llm("anthropic", model="claude-sonnet-4-6")
        worker_llm     = get_llm("anthropic", model="claude-haiku-4-5-20251001")
    """
    resolved_worker = worker_llm or supervisor_llm

    # Supervisor uses structured output — routing is its only job
    # method="function_calling" is the most reliable path for Ollama models —
    # the default json_schema mode relies on constrained decoding that some
    # Ollama models/quantizations silently ignore, returning free-form text.
    routing_llm = supervisor_llm.with_structured_output(RoutingDecision, method="function_calling")

    # Specialist LLMs
    code_llm     = resolved_worker.bind_tools([execute_python])
    math_llm     = resolved_worker.bind_tools([execute_python])
    research_llm = resolved_worker   # no tools — answers from knowledge

    # ── Node: supervisor ──────────────────────────────────────────────────
    def supervisor_node(state: MultiAgentState) -> dict:
        """
        Read the task and all prior specialist outputs, then decide
        which specialist to call next (or "DONE" to end the loop).
        """
        # Build context summary from prior agent calls
        history = ""
        for i, call in enumerate(state.get("agent_calls", []), 1):
            history += (
                f"\n--- Call {i}: {call['agent']} ---\n"
                f"Instruction: {call['instruction']}\n"
                f"Output: {call['output'][:400]}\n"
            )

        prompt = (
            f"USER TASK:\n{state['task']}\n"
            + (f"\nSPECIALIST RESULTS SO FAR:{history}" if history else "")
            + "\n\nDecide the next routing action."
        )
        messages = [
            SystemMessage(content=_SUPERVISOR_SYSTEM),
            HumanMessage(content=prompt),
        ]
        response = routing_llm.invoke(messages)
        if not isinstance(response, RoutingDecision):
            raise ValueError("Supervisor LLM did not return a valid RoutingDecision")

        return {
            "iterations": state.get("iterations", 0) + 1,
            "final_answer": response.final_answer if response.next_agent == "DONE" else "",
            "messages": [AIMessage(
                content=f"[supervisor] → {response.next_agent}: {response.reasoning}"
            )],
            # Store routing decision in a temp key for the router to read
            "_routing": response,
        }

    # ── Specialist node factory ───────────────────────────────────────────
    def _make_specialist_node(agent_name: str, llm, system: str, has_tools: bool):
        """
        Factory that returns a node function for a specialist agent.

        Encapsulates the tool-calling loop so each specialist handles
        its own execution without duplicating boilerplate.
        """
        def specialist_node(state: MultiAgentState) -> dict:
            # Pull the instruction from the last supervisor message
            last_instruction = next(
                (
                    call["instruction"] for call in reversed(state.get("agent_calls", []))
                    if call.get("_pending")
                ),
                state["task"],  # fallback to full task on first call
            )

            messages = [
                SystemMessage(content=system),
                HumanMessage(content=last_instruction),
            ]

            response = llm.invoke(messages)
            step_output = ""
            step_success = True

            if has_tools and hasattr(response, "tool_calls") and response.tool_calls:
                tool_messages: list = [response]
                all_outputs: list[str] = []

                for tc in response.tool_calls:
                    try:
                        tool_output = execute_python.invoke(tc["args"])
                        output_str = str(tool_output)
                        all_outputs.append(output_str)
                        if output_str.startswith("ERROR:"):
                            step_success = False
                    except Exception as e:
                        output_str = f"ERROR: {e}"
                        all_outputs.append(output_str)
                        step_success = False

                    tool_messages.append(
                        ToolMessage(content=output_str, tool_call_id=tc["id"])
                    )

                step_output = "\n".join(all_outputs)

                # Follow-up call to get natural language summary
                tool_messages.append(HumanMessage(content="Summarise what was done."))
                follow_up = llm.invoke([SystemMessage(content=system)] + tool_messages)
                step_output = getattr(follow_up, "content", step_output)
            else:
                step_output = getattr(response, "content", str(response))

            # Record this specialist call
            calls = list(state.get("agent_calls", []))
            calls.append({
                "agent":       agent_name,
                "instruction": last_instruction,
                "output":      step_output,
                "success":     step_success,
            })

            return {
                "agent_calls": calls,
                "messages":    [AIMessage(content=f"[{agent_name}] {step_output[:200]}")],
            }

        specialist_node.__name__ = f"{agent_name}_node"
        return specialist_node

    code_node     = _make_specialist_node("code",     code_llm,     _CODE_SYSTEM,     True)
    math_node     = _make_specialist_node("math",     math_llm,     _MATH_SYSTEM,     True)
    research_node = _make_specialist_node("research", research_llm, _RESEARCH_SYSTEM, False)

    # ── Routing function ──────────────────────────────────────────────────
    def route_to_specialist(
        state: MultiAgentState,
    ) -> Literal["code_agent", "math_agent", "research_agent", "__end__"]:
        """
        Read the supervisor's RoutingDecision from state and route accordingly.
        Also enforces the circuit breaker (max_iterations).
        """
        if state.get("final_answer"):
            return "__end__"
        if state.get("iterations", 0) >= max_iterations:
            return "__end__"

        # Pull the pending instruction from the last supervisor AIMessage
        # and inject it into agent_calls as a pending entry so specialists can read it
        last_msg = next(
            (m for m in reversed(state["messages"]) if isinstance(m, AIMessage)
             and isinstance(m.content, str) and m.content.startswith("[supervisor]")),
            None,
        )

        # Parse next_agent from the supervisor message content
        # Format: "[supervisor] → {next_agent}: {reasoning}"
        if last_msg:
            content = last_msg.content
            if isinstance(content, str):
                if "→ code:" in content:
                    return "code_agent"
                elif "→ math:" in content:
                    return "math_agent"
                elif "→ research:" in content:
                    return "research_agent"

        return "__end__"

    # ── Supervisor instruction injector ───────────────────────────────────
    # We need a clean way to pass the instruction from supervisor to specialist.
    # We do this by storing a pending agent_call entry before routing.

    def supervisor_with_injection(state: MultiAgentState) -> dict:
        """
        Extended supervisor node that injects a pending instruction entry
        into agent_calls so the specialist can find its instruction.
        """
        history = ""
        for i, call in enumerate(state.get("agent_calls", []), 1):
            if not call.get("_pending"):
                history += (
                    f"\n--- Call {i}: {call['agent']} ---\n"
                    f"Instruction: {call['instruction']}\n"
                    f"Output: {call['output'][:400]}\n"
                )

        prompt = (
            f"USER TASK:\n{state['task']}\n"
            + (f"\nSPECIALIST RESULTS SO FAR:{history}" if history else "")
            + "\n\nDecide the next routing action."
        )
        messages = [
            SystemMessage(content=_SUPERVISOR_SYSTEM),
            HumanMessage(content=prompt),
        ]
        response = routing_llm.invoke(messages)
        if not isinstance(response, RoutingDecision):
            raise ValueError("Supervisor LLM did not return a valid RoutingDecision")

        updates: dict = {
            "iterations": state.get("iterations", 0) + 1,
            "messages": [AIMessage(
                content=f"[supervisor] → {response.next_agent}: {response.reasoning}"
            )],
        }

        if response.next_agent == "DONE":
            updates["final_answer"] = response.final_answer
        else:
            # Inject pending instruction so specialist can read it
            calls = list(state.get("agent_calls", []))
            calls.append({
                "agent":       response.next_agent,
                "instruction": response.instruction,
                "output":      "",
                "success":     True,
                "_pending":    True,   # marker: specialist will overwrite this
            })
            updates["agent_calls"] = calls

        return updates

    # ── Specialist nodes that replace the pending entry ───────────────────
    def _make_clean_specialist_node(agent_name: str, llm, system: str, has_tools: bool):
        """
        Specialist node that reads the pending instruction, executes the task,
        and replaces the pending entry with the completed result.
        """
        def specialist_node(state: MultiAgentState) -> dict:
            # Find the pending instruction for this agent
            calls = list(state.get("agent_calls", []))
            pending_idx = next(
                (i for i, c in enumerate(calls)
                 if c.get("_pending") and c.get("agent") == agent_name),
                None,
            )
            instruction = (
                calls[pending_idx]["instruction"] if pending_idx is not None
                else state["task"]
            )

            messages = [
                SystemMessage(content=system),
                HumanMessage(content=instruction),
            ]

            response = llm.invoke(messages)
            step_output = ""
            step_success = True

            if has_tools and hasattr(response, "tool_calls") and response.tool_calls:
                tool_messages: list = [response]
                all_outputs: list[str] = []

                for tc in response.tool_calls:
                    try:
                        tool_output = execute_python.invoke(tc["args"])
                        output_str = str(tool_output)
                        all_outputs.append(output_str)
                        if output_str.startswith("ERROR:"):
                            step_success = False
                    except Exception as e:
                        output_str = f"ERROR: {e}"
                        all_outputs.append(output_str)
                        step_success = False

                    tool_messages.append(
                        ToolMessage(content=output_str, tool_call_id=tc["id"])
                    )

                step_output = "\n".join(all_outputs)
                tool_messages.append(HumanMessage(content="Summarise what was done."))
                follow_up = llm.invoke([SystemMessage(content=system)] + tool_messages)
                step_output = getattr(follow_up, "content", step_output)
            else:
                step_output = getattr(response, "content", str(response))

            # Replace pending entry with completed result
            if pending_idx is not None:
                calls[pending_idx] = {
                    "agent":       agent_name,
                    "instruction": instruction,
                    "output":      step_output,
                    "success":     step_success,
                }
            else:
                calls.append({
                    "agent":       agent_name,
                    "instruction": instruction,
                    "output":      step_output,
                    "success":     step_success,
                })

            return {
                "agent_calls": calls,
                "messages":    [AIMessage(content=f"[{agent_name}] {step_output[:200]}")],
            }

        specialist_node.__name__ = f"{agent_name}_node"
        return specialist_node

    clean_code_node     = _make_clean_specialist_node("code",     code_llm,     _CODE_SYSTEM,     True)
    clean_math_node     = _make_clean_specialist_node("math",     math_llm,     _MATH_SYSTEM,     True)
    clean_research_node = _make_clean_specialist_node("research", research_llm, _RESEARCH_SYSTEM, False)

    # ── Assemble graph ────────────────────────────────────────────────────
    graph = StateGraph(MultiAgentState)

    graph.add_node("supervisor",    supervisor_with_injection)
    graph.add_node("code_agent",    clean_code_node)
    graph.add_node("math_agent",    clean_math_node)
    graph.add_node("research_agent", clean_research_node)

    graph.add_edge(START, "supervisor")

    graph.add_conditional_edges(
        "supervisor",
        route_to_specialist,
        {
            "code_agent":     "code_agent",
            "math_agent":     "math_agent",
            "research_agent": "research_agent",
            "__end__":        END,
        },
    )

    # After each specialist, always return to supervisor
    graph.add_edge("code_agent",     "supervisor")
    graph.add_edge("math_agent",     "supervisor")
    graph.add_edge("research_agent", "supervisor")

    return graph.compile(checkpointer=MemorySaver())


# ---------------------------------------------------------------------------
# Runner helper
# ---------------------------------------------------------------------------

def run_multi_agent(
    graph: CompiledStateGraph,
    task: str,
    thread_id: str = "default",
    verbose: bool = False,
) -> MultiAgentResult:
    """
    Run the multi-agent orchestrator for a given task.

    Args:
        graph:     Compiled graph from build_multi_agent().
        task:      Plain English task for the orchestrator to handle.
        thread_id: Conversation thread for MemorySaver checkpointing.
        verbose:   If True, prints routing decisions and outputs to stdout.

    Returns:
        MultiAgentResult with final answer, agent call history, and metadata.
    """
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    initial_state: MultiAgentState = {
        "messages":     [HumanMessage(content=task)],
        "task":         task,
        "agent_calls":  [],
        "final_answer": "",
        "iterations":   0,
    }

    if verbose:
        print(f"\n{'='*60}\nTask: {task}\n{'='*60}")

    for step in graph.stream(initial_state, config=config, stream_mode="updates"):
        if verbose:
            for node_name, node_output in step.items():
                if node_name == "supervisor":
                    itr = node_output.get("iterations", "")
                    msgs = node_output.get("messages", [])
                    for m in msgs:
                        if hasattr(m, "content"):
                            print(f"\n[Supervisor #{itr}] {m.content}")
                    if node_output.get("final_answer"):
                        print(f"  Final: {node_output['final_answer'][:120]}")
                elif node_name.endswith("_agent"):
                    msgs = node_output.get("messages", [])
                    for m in msgs:
                        if hasattr(m, "content"):
                            print(f"[{node_name}] {str(m.content)[:200]}")

    state = graph.get_state(config).values

    agent_calls = [
        AgentCall(
            agent=c["agent"],
            instruction=c["instruction"],
            output=c["output"],
            success=c["success"],
        )
        for c in state.get("agent_calls", [])
        if not c.get("_pending")
    ]

    return MultiAgentResult(
        task=task,
        final_answer=state.get("final_answer", ""),
        agent_calls=agent_calls,
        iterations=state.get("iterations", 0),
        success=bool(state.get("final_answer")),
    )