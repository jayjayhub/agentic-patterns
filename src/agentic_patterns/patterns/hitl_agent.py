"""
src/agentic_patterns/patterns/hitl_agent.py
============================================
Pattern 5: Human-in-the-Loop (HITL) Agent — Conditional Interrupts

VERSIONS USED
-------------
  langgraph       >= 0.3.0
  langchain-core  >= 0.3.0
  pydantic        >= 2.0.0
  Python          >= 3.11

WHAT IS HUMAN-IN-THE-LOOP?
----------------------------
An agent that pauses execution at conditional checkpoints and waits for
a human to approve, reject, or edit a proposed action before continuing.

Unlike static breakpoints (interrupt_before / interrupt_after at node
boundaries), this pattern uses the `interrupt()` function directly inside
node logic — pausing only when a runtime condition is met (e.g. the action
is classified as high-risk).

HOW interrupt() WORKS
----------------------
1. Agent proposes an action and classifies its risk level.
2. If risk >= threshold: `interrupt(payload)` is called inside the node.
3. LangGraph serialises the full state snapshot to the checkpointer and
   returns control to the caller. The graph is now "frozen".
4. The caller inspects the interrupt payload and collects a human decision.
5. The caller resumes by passing `Command(resume=decision)` to the graph.
6. The node re-executes from the top — `interrupt()` returns the decision
   immediately instead of pausing again.
7. The node uses the decision to approve, reject, or apply an edit.

CRITICAL: IDEMPOTENCY BEFORE interrupt()
-----------------------------------------
When a node resumes, it re-executes from the beginning of the function.
Any side effects placed BEFORE the interrupt() call will run TWICE.
This implementation places all side effects AFTER the interrupt decision
is received, ensuring safe re-entry.

RISK CLASSIFICATION
--------------------
  LOW      — auto-approved, no human needed
  MEDIUM   — human sees a warning, can approve or reject
  HIGH     — hard stop, human must explicitly approve or reject
  CRITICAL — hard stop, human must also provide written justification

GRAPH STRUCTURE
---------------
  [START]
     |
  [planner]    proposes next action + risk level
     |
  [risk_gate]  LOW → auto-approve → [executor]
               MEDIUM/HIGH/CRITICAL → interrupt() → wait for human
                  approved  → [executor]
                  rejected  → [planner]   (replan with feedback)
                  edited    → [executor]  (with modified args)
     |
  [executor]   runs the approved action using tools
     |
  [replanner]  done? → [END]   more? → [planner]

PUBLIC API
----------
  build_hitl_agent(llm, tools, risk_threshold, max_iterations) -> CompiledStateGraph
  run_hitl_agent(graph, goal, thread_id, approval_callback, verbose) -> HitlResult
  ApprovalRequest  — surfaced to the human at interrupt time
  ApprovalDecision — returned by the human to resume the graph
  RiskLevel        — Literal type for risk classification
"""

from dataclasses import dataclass, field
from typing import Annotated, Callable, Literal
import operator

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

# Register ApprovalRequest with LangGraph's msgpack serialiser so it can
# be safely checkpointed when interrupt() freezes the graph state.
# Without this, LangGraph emits a deprecation warning and will block
# serialisation in a future version.
try:
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    _ALLOWED_MODULES = getattr(JsonPlusSerializer, '_allowed_extra_modules', None)
    if _ALLOWED_MODULES is not None:
        _ALLOWED_MODULES.add('agentic_patterns.patterns.hitl_agent')
except Exception:
    pass  # serialiser API may differ across versions — warning is non-fatal
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from agentic_patterns.patterns.reflection_agent import execute_python


# ---------------------------------------------------------------------------
# Risk level type
# ---------------------------------------------------------------------------

RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]

_RISK_ORDER: dict[str, int] = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


# ---------------------------------------------------------------------------
# Structured output schemas
# ---------------------------------------------------------------------------

class ActionProposal(BaseModel):
    """Planner's proposed next action with risk classification."""
    action:       str       = Field(description="Clear description of the proposed action.")
    tool_name:    str       = Field(description="Tool to use. 'none' if no tool needed.")
    tool_args:    dict      = Field(default_factory=dict, description="Arguments for the tool.")
    risk_level:   RiskLevel = Field(description="Risk classification: LOW/MEDIUM/HIGH/CRITICAL.")
    risk_reason:  str       = Field(description="One sentence explaining the risk level.")
    is_final:     bool      = Field(default=False, description="True if goal is complete.")
    final_answer: str       = Field(default="", description="Final answer when is_final=True.")


class ReplannerDecision(BaseModel):
    """Replanner decision after executor completes a step."""
    is_complete:  bool = Field(description="True if the goal is fully achieved.")
    final_answer: str  = Field(default="", description="Final answer when is_complete=True.")
    next_action:  str  = Field(default="", description="Hint for the planner's next action.")


# ---------------------------------------------------------------------------
# Human interaction dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ApprovalRequest:
    """
    Payload surfaced to the human when an interrupt is triggered.

    Attributes:
        action:      Proposed action description.
        tool_name:   Tool that will be called (or "none").
        tool_args:   Arguments that will be passed to the tool.
        risk_level:  Classified risk level.
        risk_reason: Why the agent classified it this way.
        thread_id:   Graph thread for correlation.
    """
    action:      str
    tool_name:   str
    tool_args:   dict
    risk_level:  RiskLevel
    risk_reason: str
    thread_id:   str = "unknown"


@dataclass
class ApprovalDecision:
    """
    Human's response to an ApprovalRequest.

    Attributes:
        approved:      True to proceed, False to reject.
        edited_args:   Replace tool_args with these before executing (optional).
        justification: Required for CRITICAL actions. Stored in audit trail.
        feedback:      Note for the agent when rejecting (guides replanning).
    """
    approved:      bool
    edited_args:   dict | None = None
    justification: str = ""
    feedback:      str = ""


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class AuditEntry:
    """Single entry in the HITL audit trail."""
    action:        str
    tool_name:     str
    tool_args:     dict
    risk_level:    RiskLevel
    risk_reason:   str
    decision:      str        # "auto_approved", "approved", "edited", "rejected"
    justification: str = ""
    output:        str = ""
    success:       bool = True


@dataclass
class HitlResult:
    """
    Final output of the HITL agent loop.

    Attributes:
        goal:         Original user goal.
        final_answer: Agent's consolidated answer.
        audit_trail:  Every action proposed, its risk, and the human decision.
        iterations:   Number of planner cycles.
        interrupts:   Number of times a human was asked for approval.
        success:      True if final_answer was produced.
    """
    goal:         str
    final_answer: str = ""
    audit_trail:  list[AuditEntry] = field(default_factory=list)
    iterations:   int = 0
    interrupts:   int = 0
    success:      bool = False


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

class HitlState(TypedDict):
    """Shared state flowing through every node in the HITL graph."""
    messages:     Annotated[list, operator.add]
    goal:         str
    proposal:     dict       # current ActionProposal serialised as dict
    audit_trail:  list[dict]
    final_answer: str
    iterations:   int
    interrupts:   int
    feedback:     str        # rejection feedback from human → guides replanning


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

_PLANNER_SYSTEM = """
You are a careful planning agent. Given a goal and any feedback from previous steps,
propose the single next action to take.

AVAILABLE TOOL:
  execute_python(code: str) -> str
    Runs Python code in a subprocess and returns stdout or the error.
    Use for ANY step that involves writing or running Python code.
    tool_args must be: {"code": "<complete Python source including print() calls>"}

For each action you must:
1. Describe it clearly in plain English.
2. Set tool_name:
   - "execute_python" if ANY code needs to be written or executed.
   - "none" ONLY for pure reasoning steps with absolutely no code.
3. Provide COMPLETE tool_args["code"] with print() statements so output is visible.
   NEVER leave tool_args empty when tool_name="execute_python".
4. Classify risk honestly:
   LOW      — pure reasoning only, no code, no side effects
   MEDIUM   — executing read-only or print-only Python code
   HIGH     — code that writes files, modifies system state, or calls external APIs
   CRITICAL — irreversible operations: deletes data, financial calls, security changes
5. Explain risk classification in one sentence.

RULE: Any step involving Python code MUST use tool_name="execute_python".

If the goal is fully achieved based on prior outputs, set is_final=True and
write a final_answer summarising what was accomplished.

RULE: Never set is_final=True on your very first proposal if the goal requires
running code or taking an action. You must propose and execute at least one
real action first — do not claim success without an actual COMPLETED STEPS
entry to back it up.
""".strip()

_REPLANNER_SYSTEM = """
You are a strategic replanner. Review the completed action and its output,
then decide if the goal is fully achieved or if more steps are needed.

Rules:
- Only set is_complete=True if the goal has been ACTUALLY achieved with real output.
- If the last step output is "No tool executed." the goal is NOT complete.
- If the output contains a Python error (starts with ERROR:), the goal is NOT complete.
- If code was supposed to run but did not run, the goal is NOT complete.

If complete: set is_complete=True and write a final_answer summarising the results.
If not complete: set is_complete=False. Leave final_answer empty.
""".strip()


# ---------------------------------------------------------------------------
# Default CLI approval callback
# ---------------------------------------------------------------------------

def cli_approval_callback(request: ApprovalRequest) -> ApprovalDecision:
    """
    Default human approval callback using stdin/stdout.

    Replace with a web UI, Slack bot, or email handler in production.

    Args:
        request: The ApprovalRequest surfaced by the interrupt.

    Returns:
        ApprovalDecision with the human's choice.
    """
    print(f"\n{'='*60}")
    print("  HUMAN APPROVAL REQUIRED")
    print(f"{'='*60}")
    print(f"  Risk Level  : {request.risk_level}")
    print(f"  Risk Reason : {request.risk_reason}")
    print(f"  Action      : {request.action}")
    print(f"  Tool        : {request.tool_name}")
    print(f"  Args        : {request.tool_args}")
    print(f"{'='*60}")

    while True:
        choice = input("  Decision [a=approve / r=reject / e=edit args]: ").strip().lower()
        if choice == "a":
            justification = ""
            if request.risk_level == "CRITICAL":
                justification = input("  CRITICAL — enter justification: ").strip()
            return ApprovalDecision(approved=True, justification=justification)
        elif choice == "r":
            while True:
                feedback = input("  Rejection feedback for agent (required): ").strip()
                if feedback:
                    break
                print("  Feedback is required so the agent knows what to change.")
            return ApprovalDecision(approved=False, feedback=feedback)
        elif choice == "e":
            print(f"  Current args: {request.tool_args}")
            raw = input("  New args as key=value pairs (comma-separated): ")
            try:
                edited = dict(
                    kv.strip().split("=", 1)
                    for kv in raw.split(",") if "=" in kv
                )
                return ApprovalDecision(approved=True, edited_args=edited)
            except Exception:
                print("  Could not parse args. Try again.")
        else:
            print("  Please enter 'a', 'r', or 'e'.")


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_hitl_agent(
    llm: BaseChatModel,
    tools: list[BaseTool] | None = None,
    risk_threshold: RiskLevel = "MEDIUM",
    max_iterations: int = 8,
) -> CompiledStateGraph:
    """
    Build and compile a Human-in-the-Loop agent as a LangGraph StateGraph.

    Uses interrupt() inside risk_gate_node for conditional pausing.
    Only actions at or above risk_threshold trigger a human interrupt.

    Args:
        llm:            Any LangChain BaseChatModel from get_llm().
                        Must support tool calling and structured output.
        tools:          Tools available to the executor.
                        Defaults to [execute_python].
        risk_threshold: Minimum risk level that triggers a human interrupt.
                        "LOW"      → never interrupt (not recommended)
                        "MEDIUM"   → interrupt on MEDIUM, HIGH, CRITICAL
                        "HIGH"     → interrupt on HIGH and CRITICAL only
                        "CRITICAL" → interrupt on CRITICAL only
        max_iterations: Circuit breaker — stops after this many planner cycles.

    Returns:
        A compiled LangGraph CompiledStateGraph with MemorySaver checkpointer.
    """
    resolved_tools = tools if tools is not None else [execute_python]

    def _exceeds_threshold(risk: RiskLevel) -> bool:
        return _RISK_ORDER[risk] >= _RISK_ORDER[risk_threshold]

    # method="function_calling" is required for OpenAI when Pydantic models
    # use default_factory fields. OpenAI strict mode does not support them,
    # but the function_calling path handles defaults correctly.
    # Anthropic and Ollama are unaffected by this parameter.
    planner_llm   = llm.with_structured_output(ActionProposal,    method="function_calling")
    replanner_llm = llm.with_structured_output(ReplannerDecision, method="function_calling")
    executor_llm  = llm.bind_tools(resolved_tools)

    # ── Node: planner ─────────────────────────────────────────────────────
    def planner_node(state: HitlState) -> dict:
        """Propose the next action with risk classification."""
        feedback_section = (
            f"\nFEEDBACK FROM LAST REJECTION:\n{state['feedback']}\n"
            if state.get("feedback") else ""
        )
        history = "\n".join(
            f"  - [{e['risk_level']}] {e['action']} → {e['decision']}: "
            + (f"REJECTED — {e['output']}" if e['decision'] == "rejected" else e['output'][:80])
            for e in state.get("audit_trail", [])
        )
        prompt = (
            f"GOAL:\n{state['goal']}\n"
            + (f"\nCOMPLETED STEPS:\n{history}\n" if history else "")
            + feedback_section
            + "\nPropose the next single action."
        )
        messages = [
            SystemMessage(content=_PLANNER_SYSTEM),
            HumanMessage(content=prompt),
        ]
        response = planner_llm.invoke(messages)
        if not isinstance(response, ActionProposal):
            raise ValueError("Planner LLM did not return a valid ActionProposal")

        return {
            "proposal":     response.model_dump(),
            "iterations":   state.get("iterations", 0) + 1,
            "feedback":     "",
            "final_answer": response.final_answer if response.is_final else "",
            "messages":     [AIMessage(
                content=f"[planner] [{response.risk_level}] {response.action}"
            )],
        }

    # ── Node: risk_gate ───────────────────────────────────────────────────
    def risk_gate_node(state: HitlState) -> dict:
        """
        Conditional interrupt node — pauses when risk >= threshold.

        IDEMPOTENCY: All reads happen before interrupt(). No side effects
        before the call — safe to re-execute on resume.
        """
        proposal = state["proposal"]
        risk     = proposal["risk_level"]
        trail    = list(state.get("audit_trail", []))

        # Auto-approve if below threshold
        if not _exceeds_threshold(risk):
            trail.append({
                "action":        proposal["action"],
                "tool_name":     proposal["tool_name"],
                "tool_args":     proposal["tool_args"],
                "risk_level":    risk,
                "risk_reason":   proposal["risk_reason"],
                "decision":      "auto_approved",
                "justification": "",
                "output":        "",
                "success":       True,
            })
            return {
                "audit_trail": trail,
                "feedback":    "",
                "messages":    [AIMessage(
                    content=f"[risk_gate] AUTO-APPROVED [{risk}]"
                )],
            }

        # Build interrupt payload (read-only — safe for re-entry)
        request = ApprovalRequest(
            action=proposal["action"],
            tool_name=proposal["tool_name"],
            tool_args=proposal["tool_args"],
            risk_level=risk,
            risk_reason=proposal["risk_reason"],
        )

        # Pause here — resumes with ApprovalDecision from human
        decision: ApprovalDecision = interrupt(request)

        # Apply human decision (side effects happen here, after interrupt)
        if decision.approved:
            if decision.edited_args:
                proposal = {**proposal, "tool_args": decision.edited_args}

            trail.append({
                "action":        proposal["action"],
                "tool_name":     proposal["tool_name"],
                "tool_args":     proposal["tool_args"],
                "risk_level":    risk,
                "risk_reason":   proposal["risk_reason"],
                "decision":      "edited" if decision.edited_args else "approved",
                "justification": decision.justification,
                "output":        "",
                "success":       True,
            })
            return {
                "proposal":    proposal,
                "audit_trail": trail,
                "interrupts":  state.get("interrupts", 0) + 1,
                "feedback":    "",
                "messages":    [AIMessage(content=f"[risk_gate] APPROVED [{risk}]")],
            }
        else:
            trail.append({
                "action":        proposal["action"],
                "tool_name":     proposal["tool_name"],
                "tool_args":     proposal["tool_args"],
                "risk_level":    risk,
                "risk_reason":   proposal["risk_reason"],
                "decision":      "rejected",
                "justification": "",
                "output":        f"Rejected: {decision.feedback}",
                "success":       False,
            })
            return {
                "audit_trail": trail,
                "interrupts":  state.get("interrupts", 0) + 1,
                "feedback":    decision.feedback or "The human rejected this action. Try a different approach.",
                "messages":    [AIMessage(
                    content=f"[risk_gate] REJECTED: {decision.feedback or 'no feedback given'}"
                )],
            }

    # ── Node: executor ────────────────────────────────────────────────────
    def executor_node(state: HitlState) -> dict:
        """Execute the approved action using the specified tool."""
        proposal = state["proposal"]
        trail    = list(state.get("audit_trail", []))

        if proposal.get("is_final"):
            return {}

        tool_name    = proposal.get("tool_name", "none")
        tool_args    = proposal.get("tool_args", {})
        step_output  = ""
        step_success = True

        if tool_name != "none":
            fn = next((t for t in resolved_tools if t.name == tool_name), None)
            if fn:
                try:
                    result       = fn.invoke(tool_args)
                    step_output  = str(result)
                    step_success = not step_output.startswith("ERROR:")
                except Exception as e:
                    step_output  = f"ERROR: {e}"
                    step_success = False
            else:
                step_output  = f"ERROR: Unknown tool '{tool_name}'"
                step_success = False
        else:
            step_output = "No tool executed."

        # Update the last audit entry with the execution result
        if trail:
            trail[-1] = {**trail[-1], "output": step_output, "success": step_success}

        return {
            "audit_trail": trail,
            "messages":    [AIMessage(
                content=f"[executor] {tool_name}: {step_output[:200]}"
            )],
        }

    # ── Node: replanner ───────────────────────────────────────────────────
    def replanner_node(state: HitlState) -> dict:
        """Review the last step and decide if the goal is complete."""
        trail       = state.get("audit_trail", [])
        last_output = trail[-1].get("output", "") if trail else ""

        prompt = (
            f"GOAL:\n{state['goal']}\n\n"
            f"LAST ACTION: {state['proposal'].get('action', '')}\n"
            f"OUTPUT: {last_output}\n\n"
            f"COMPLETED STEPS: {len([e for e in trail if e['decision'] != 'rejected'])}\n\n"
            "Is the goal fully achieved? Write final_answer if yes."
        )
        messages = [
            SystemMessage(content=_REPLANNER_SYSTEM),
            HumanMessage(content=prompt),
        ]
        response = replanner_llm.invoke(messages)
        if not isinstance(response, ReplannerDecision):
            raise ValueError("Replanner LLM did not return a valid ReplannerDecision")

        updates: dict = {
            "messages": [AIMessage(
                content=f"[replanner] complete={response.is_complete}"
            )],
        }
        if response.is_complete:
            updates["final_answer"] = response.final_answer
        return updates

    # ── Routing ───────────────────────────────────────────────────────────

    def after_planner(state: HitlState) -> Literal["risk_gate", "__end__"]:
        if state.get("final_answer"):
            return "__end__"
        if state.get("iterations", 0) >= max_iterations:
            return "__end__"
        return "risk_gate"

    def after_risk_gate(
        state: HitlState,
    ) -> Literal["executor", "planner", "__end__"]:
        trail = state.get("audit_trail", [])
        if trail and trail[-1].get("decision") == "rejected":
            return "planner"
        if state.get("iterations", 0) >= max_iterations:
            return "__end__"
        return "executor"

    def after_replanner(state: HitlState) -> Literal["planner", "__end__"]:
        if state.get("final_answer"):
            return "__end__"
        if state.get("iterations", 0) >= max_iterations:
            return "__end__"
        return "planner"

    # ── Assemble graph ────────────────────────────────────────────────────
    graph = StateGraph(HitlState)

    graph.add_node("planner",   planner_node)
    graph.add_node("risk_gate", risk_gate_node)
    graph.add_node("executor",  executor_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")

    graph.add_conditional_edges(
        "planner",
        after_planner,
        {"risk_gate": "risk_gate", "__end__": END},
    )
    graph.add_conditional_edges(
        "risk_gate",
        after_risk_gate,
        {"executor": "executor", "planner": "planner", "__end__": END},
    )
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges(
        "replanner",
        after_replanner,
        {"planner": "planner", "__end__": END},
    )

    return graph.compile(checkpointer=MemorySaver())


# ---------------------------------------------------------------------------
# Runner helper
# ---------------------------------------------------------------------------

def run_hitl_agent(
    graph: CompiledStateGraph,
    goal: str,
    thread_id: str = "default",
    approval_callback: Callable[[ApprovalRequest], ApprovalDecision] = cli_approval_callback,
    verbose: bool = False,
) -> HitlResult:
    """
    Run the HITL agent, handling interrupts via approval_callback.

    Manages the interrupt/resume loop automatically:
      1. Streams the graph until an interrupt is raised.
      2. Calls approval_callback(request) to get the human decision.
      3. Resumes the graph with Command(resume=decision).
      4. Repeats until the graph reaches END.

    Args:
        graph:             Compiled graph from build_hitl_agent().
        goal:              Plain English goal for the agent.
        thread_id:         Conversation thread for MemorySaver.
        approval_callback: Receives ApprovalRequest, returns ApprovalDecision.
                           Defaults to cli_approval_callback (stdin/stdout).
                           Replace with web/Slack/email handler in production.
        verbose:           If True, prints node progress to stdout.

    Returns:
        HitlResult with final answer, audit trail, and interrupt count.
    """
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    initial_state: HitlState = {
        "messages":     [HumanMessage(content=goal)],
        "goal":         goal,
        "proposal":     {},
        "audit_trail":  [],
        "final_answer": "",
        "iterations":   0,
        "interrupts":   0,
        "feedback":     "",
    }

    if verbose:
        print(f"\n{'='*60}\nGoal: {goal}\n{'='*60}")

    def _stream_until_interrupt(inputs_or_command) -> object | None:
        """
        Stream graph until interrupt or completion. Returns interrupt if found.

        When interrupt() fires, LangGraph injects a special interrupt tuple
        into the stream instead of the normal {node_name: dict} update.
        We guard against that so verbose logging never calls .items() on a tuple.
        """
        for step in graph.stream(
            inputs_or_command, config=config, stream_mode="updates"
        ):
            # Guard: interrupt signals arrive as tuples, not dicts
            if not isinstance(step, dict):
                continue
            if verbose:
                for node_name, node_output in step.items():
                    if not isinstance(node_output, dict):
                        continue
                    for m in node_output.get("messages", []):
                        if hasattr(m, "content"):
                            print(f"  {m.content[:120]}")

        state = graph.get_state(config)
        for task in (state.tasks or []):
            if hasattr(task, "interrupts") and task.interrupts:
                return task.interrupts[0]
        return None

    interrupt_obj = _stream_until_interrupt(initial_state)

    while interrupt_obj is not None:
        request: ApprovalRequest = interrupt_obj.value

        if verbose:
            print(f"\n[INTERRUPT] {request.risk_level} | {request.action}")

        decision = approval_callback(request)

        if verbose:
            print(f"[HUMAN] {'APPROVED' if decision.approved else 'REJECTED'}")

        interrupt_obj = _stream_until_interrupt(Command(resume=decision))

    state = graph.get_state(config).values

    return HitlResult(
        goal=goal,
        final_answer=state.get("final_answer", ""),
        audit_trail=[
            AuditEntry(
                action=e["action"],
                tool_name=e["tool_name"],
                tool_args=e["tool_args"],
                risk_level=e["risk_level"],
                risk_reason=e["risk_reason"],
                decision=e["decision"],
                justification=e.get("justification", ""),
                output=e.get("output", ""),
                success=e.get("success", True),
            )
            for e in state.get("audit_trail", [])
        ],
        iterations=state.get("iterations", 0),
        interrupts=state.get("interrupts", 0),
        success=bool(state.get("final_answer")),
    )