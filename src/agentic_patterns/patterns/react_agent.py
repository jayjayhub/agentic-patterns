"""
src/agentic_patterns/patterns/react_agent.py
============================
Pattern 1: ReAct (Reason + Act) Agent

VERSIONS USED
-------------
  langgraph       >= 0.3.0   (StateGraph, ToolNode, MessagesState)
  langchain-core  >= 0.3.0   (BaseChatModel, tool decorator)
  Python          >= 3.11

WHAT IS ReAct?
--------------
ReAct (Reasoning + Acting) is the foundational agentic loop introduced in:
  Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models" (2022)
  https://arxiv.org/abs/2210.03629

The loop has three steps that repeat until the LLM stops calling tools:
  1. REASON   — LLM reads the conversation history and decides what to do
  2. ACT      — LLM emits a tool call (or a final answer)
  3. OBSERVE  — tool result is appended to history; loop back to step 1

WHY StateGraph INSTEAD OF create_react_agent?
----------------------------------------------
`langgraph.prebuilt.create_react_agent` was deprecated in LangGraph v1.0
in favour of `langchain.agents.create_agent`, which was then removed in
langchain v1.1.0. The underlying primitive — StateGraph — is stable and
is what both wrappers were built on. Building directly on StateGraph:
  - Avoids chasing deprecated wrappers across releases
  - Makes the loop logic explicit and easy to read/extend
  - Is the same foundation used for every other pattern in this project

LCEL ALTERNATIVE (mentioned for learning purposes)
---------------------------------------------------
Before LangGraph, the same loop was written with LangChain Expression Language:

    from langchain.agents import AgentExecutor, create_tool_calling_agent
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ])
    agent  = create_tool_calling_agent(llm, tools, prompt)
    runner = AgentExecutor(agent=agent, tools=tools, verbose=True)
    runner.invoke({"input": "...", "chat_history": []})

Limitations vs StateGraph:
  - No native streaming of intermediate steps
  - No built-in checkpointing / memory across turns
  - No conditional branching or custom node injection
  - AgentExecutor itself is deprecated as of LangChain 0.2

GRAPH STRUCTURE
---------------
    [START]
       |
    [agent]  <----+
       |          |
   tool calls?    |
    yes |     no  |
    [tools] ------+
       |
    [END]   (when agent returns no tool calls)

PUBLIC API
----------
    build_react_agent(llm, tools, system_prompt) -> CompiledStateGraph
    run_react_agent(graph, user_input, thread_id) -> str
"""

from typing import Annotated, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    """
    The shared state object that flows through every node in the graph.

    messages uses add_messages as its reducer, which means each node
    appends to the list rather than replacing it. This is how the full
    conversation history is maintained across the loop.

    Annotated[list, add_messages] is the LangGraph convention for a
    message accumulator. Without the reducer, each node would overwrite
    the previous messages.
    """
    messages: Annotated[list, add_messages]


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_react_agent(
    llm: BaseChatModel,
    tools: list[BaseTool],
    system_prompt: str = "You are a helpful assistant.",
) -> CompiledStateGraph:
    """
    Build and compile a ReAct agent as a LangGraph StateGraph.

    The graph has two nodes:
      - "agent"  calls the LLM with the current message history
      - "tools"  executes whatever tool calls the LLM requested

    Args:
        llm:           Any LangChain BaseChatModel (from get_llm()).
                       Must support tool calling (bind_tools).
        tools:         List of @tool-decorated functions or BaseTool instances.
        system_prompt: Instruction string prepended to every conversation.

    Returns:
        A compiled LangGraph CompiledStateGraph ready for invoke() / stream().

    Memory:
        Uses MemorySaver (in-process) for checkpointing. Pass a thread_id
        in the config to maintain conversation history across calls.
        Swap MemorySaver for SqliteSaver or PostgresSaver for persistence.
    """
    # Bind tools to the LLM so it knows what it can call.
    # bind_tools() adds the tool schemas to every API request automatically.
    llm_with_tools = llm.bind_tools(tools)

    # ── Node: agent ─────────────────────────────────────────────────────────
    def agent_node(state: AgentState) -> dict:
        """
        Call the LLM with the current message history.

        Prepends the system prompt on every call so the model always
        has its instructions regardless of conversation length.

        Returns a dict with "messages" key containing the LLM response.
        The add_messages reducer appends it to state["messages"].
        """
        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        response: AIMessage = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    # ── Node: tools ──────────────────────────────────────────────────────────
    # ToolNode is a prebuilt LangGraph node that:
    #   1. Reads tool_calls from the last AIMessage in state["messages"]
    #   2. Executes each tool
    #   3. Returns ToolMessage results to be appended to state["messages"]
    tool_node = ToolNode(tools)

    # ── Routing function ─────────────────────────────────────────────────────
    def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
        """
        Decide whether to call tools or end the loop.

        Reads the last message. If it contains tool_calls, route to
        the tools node. If not, the agent is done — route to END.

        This is the conditional edge function LangGraph calls after
        each agent node execution.
        """
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return "__end__"

    # ── Build the graph ───────────────────────────────────────────────────────
    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    # Entry point: always start at the agent node
    graph.add_edge(START, "agent")

    # After the agent node: conditionally go to tools or end
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools":   "tools",   # tool calls present: execute tools
            "__end__": END,       # no tool calls: return final answer
        },
    )

    # After tools: always go back to agent (the Observe -> Reason loop)
    graph.add_edge("tools", "agent")

    # MemorySaver persists state across calls with the same thread_id.
    # This is what enables multi-turn conversations.
    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Runner helper
# ---------------------------------------------------------------------------

def run_react_agent(
    graph: CompiledStateGraph,
    user_input: str,
    thread_id: str = "default",
    stream: bool = False,
) -> str:
    """
    Invoke the compiled ReAct graph with a user message.

    Args:
        graph:      Compiled graph returned by build_react_agent().
        user_input: The user's message string.
        thread_id:  Conversation thread identifier. Messages within the
                    same thread_id are remembered across calls (via MemorySaver).
                    Use a unique ID per user/session in production.
        stream:     If True, prints intermediate steps as they happen.
                    Useful for demos and debugging. Returns same final string.

    Returns:
        The agent's final text response as a plain string.
    """
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    inputs = {"messages": [{"role": "user", "content": user_input}]}

    if stream:
        final_message = None
        for chunk in graph.stream(inputs, config=config, stream_mode="updates"):
            for node_name, node_output in chunk.items():
                messages = node_output.get("messages", [])
                for msg in messages:
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        print(f"  [agent] calling tool: {[tc['name'] for tc in msg.tool_calls]}")
                    elif hasattr(msg, "name"):
                        print(f"  [tool:{msg.name}] {str(msg.content)[:120]}")
                    elif hasattr(msg, "content") and node_name == "agent":
                        final_message = msg
        return final_message.content if final_message else ""

    # Non-streaming: invoke and extract the last AIMessage
    result = graph.invoke(inputs, config=config)
    messages: list = result.get("messages", [])
    last_ai = next(
        (m for m in reversed(messages) if isinstance(m, AIMessage)),
        None,
    )
    if last_ai is None:
        return ""
    content = last_ai.content
    return content if isinstance(content, str) else str(content)