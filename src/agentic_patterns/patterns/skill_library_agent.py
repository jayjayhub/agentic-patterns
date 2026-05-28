"""
src/agentic_patterns/patterns/skill_library_agent.py
======================================================
Pattern 8: Skill Library Agent (Dynamic Tool Selection)

VERSIONS USED
-------------
  langgraph       >= 0.3.0
  langchain-core  >= 0.3.0
  pydantic        >= 2.0.0
  Python          >= 3.11

WHAT IS THE SKILL LIBRARY PATTERN?
-------------------------------------
An agent that manages a library of many tools and dynamically selects
the most relevant subset before each run, rather than loading all tools
into the LLM context on every request.

This solves a real production problem:
  - LLMs have context window limits
  - Too many tools confuse the model and reduce accuracy
  - Not all tools are relevant to every query

The pattern adds a SELECTION step before the standard ReAct loop:

  user query
      |
  [selector]  — picks top-K relevant tools from the full library
      |
  [agent]     — runs ReAct with only the selected tools
      |
  [tools]     — executes selected tool calls
      |
  [END]

SELECTION STRATEGIES (Option C — both)
----------------------------------------
  SEMANTIC (default):
    Embed the user query and each tool's description.
    Retrieve top-K tools by cosine similarity.
    Uses InMemoryVectorStore from langchain-core (no extra deps).
    Fast, cheap, scales to hundreds of tools.

  LLM (fallback):
    Send all tool descriptions to the LLM and ask it to pick relevant ones.
    More accurate for nuanced queries.
    Used automatically when no embedding model is provided.

The pattern defaults to semantic search when an embedding model is
configured. If embeddings=None, it falls back to LLM-based selection.

HOW THIS DIFFERS FROM react_agent.py
--------------------------------------
  react_agent.py         — all tools always available, LLM picks at runtime
  skill_library_agent.py — selection step narrows the tool set first,
                           then ReAct runs with a focused subset

HOW THIS DIFFERS FROM router_agent.py
---------------------------------------
  router_agent.py        — classifies into ONE intent, dispatches to handler
  skill_library_agent.py — selects MULTIPLE relevant tools, runs ReAct loop

GRAPH STRUCTURE
---------------
  [START]
     |
  [selector]  picks top-K tools from library (semantic or LLM-based)
     |
  [agent]  <──────────────────────────────┐
     |                                    │
  tool calls?                             │
  YES → [tools] (selected tools only) ────┘
  NO  → [END]

PUBLIC API
----------
  Skill                  — dataclass wrapping a BaseTool with metadata
  SkillLibrary           — manages the full tool collection + selection logic
  build_skill_agent(llm, library, top_k, system_prompt) -> CompiledStateGraph
  run_skill_agent(graph, library, user_input, thread_id) -> SkillAgentResult
"""

import operator
from dataclasses import dataclass, field
from typing import Annotated, Literal

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_core.vectorstores import InMemoryVectorStore
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


# ---------------------------------------------------------------------------
# Skill — a tool with extra metadata for the library
# ---------------------------------------------------------------------------

@dataclass
class Skill:
    """
    A tool registered in the SkillLibrary.

    Attributes:
        tool:        The LangChain BaseTool (decorated with @tool or subclass).
        category:    Optional grouping label (e.g. "math", "text", "io").
                     Used for display and optional category-based filtering.
        tags:        Additional keywords that improve semantic search recall.
                     Add synonyms or related terms the description might miss.
        always_include: If True, this skill is always selected regardless of
                     query. Useful for essential utilities (e.g. a calculator).
    """
    tool:           BaseTool
    category:       str = "general"
    tags:           list[str] = field(default_factory=list)
    always_include: bool = False

    @property
    def name(self) -> str:
        return self.tool.name

    @property
    def description(self) -> str:
        return self.tool.description or ""

    def search_text(self) -> str:
        """
        Build the text used for embedding and similarity search.
        Combines name, description, category, and tags for richer matching.
        """
        parts = [
            f"Tool: {self.name}",
            f"Description: {self.description}",
            f"Category: {self.category}",
        ]
        if self.tags:
            parts.append(f"Tags: {', '.join(self.tags)}")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# LLM selection schema (used for LLM fallback)
# ---------------------------------------------------------------------------

class SkillSelection(BaseModel):
    """Structured output for LLM-based skill selection."""
    selected_tool_names: list[str] = Field(
        description="Names of the tools most relevant to the user query."
    )
    reasoning: str = Field(
        description="One sentence explaining why these tools were selected."
    )


# ---------------------------------------------------------------------------
# Skill Library
# ---------------------------------------------------------------------------

class SkillLibrary:
    """
    A registry of skills that supports dynamic selection.

    Manages the full collection of tools and provides two selection methods:
      - semantic_select: embedding-based cosine similarity (fast, scalable)
      - llm_select:      LLM-based selection (accurate, uses token budget)

    Usage:
        library = SkillLibrary(embeddings=OpenAIEmbeddings())
        library.register(Skill(my_tool, category="math", tags=["arithmetic"]))
        library.build_index()   # call once after all skills are registered

        selected = library.select("calculate compound interest", top_k=3)
    """

    def __init__(self, embeddings: Embeddings | None = None) -> None:
        """
        Args:
            embeddings: LangChain Embeddings model for semantic search.
                        If None, LLM-based fallback is used instead.
                        Recommended: OpenAIEmbeddings(), OllamaEmbeddings(),
                        or HuggingFaceEmbeddings() for local.
        """
        self._skills:     dict[str, Skill] = {}   # name → Skill
        self._embeddings: Embeddings | None = embeddings
        self._store:      InMemoryVectorStore | None = None
        self._indexed:    bool = False

    # ── Registration ──────────────────────────────────────────────────────

    def register(self, skill: Skill) -> "SkillLibrary":
        """
        Add a skill to the library.

        Calling register() after build_index() invalidates the index.
        Call build_index() again before selecting.

        Returns self for method chaining:
            library.register(skill_a).register(skill_b).build_index()
        """
        self._skills[skill.name] = skill
        self._indexed = False   # index needs rebuild
        return self

    def register_many(self, skills: list[Skill]) -> "SkillLibrary":
        """Register multiple skills at once."""
        for skill in skills:
            self.register(skill)
        return self

    @property
    def all_skills(self) -> list[Skill]:
        return list(self._skills.values())

    @property
    def all_tools(self) -> list[BaseTool]:
        return [s.tool for s in self._skills.values()]

    def get_tools_by_names(self, names: list[str]) -> list[BaseTool]:
        """Resolve a list of tool names to actual BaseTool objects."""
        return [
            self._skills[name].tool
            for name in names
            if name in self._skills
        ]

    def __len__(self) -> int:
        return len(self._skills)

    # ── Index build ───────────────────────────────────────────────────────

    def build_index(self) -> "SkillLibrary":
        """
        Build the vector index for semantic search.

        Must be called after all skills are registered and before
        semantic_select() is used. Safe to call multiple times.

        If no embeddings model is configured, this is a no-op
        (LLM fallback will be used instead).
        """
        if self._embeddings is None:
            return self

        documents = [
            Document(
                page_content=skill.search_text(),
                metadata={"tool_name": skill.name},
            )
            for skill in self._skills.values()
        ]

        if not documents:
            return self

        self._store = InMemoryVectorStore.from_documents(
            documents, embedding=self._embeddings
        )
        self._indexed = True
        return self

    # ── Selection methods ─────────────────────────────────────────────────

    def semantic_select(
        self, query: str, top_k: int = 5
    ) -> list[Skill]:
        """
        Select the top-K most relevant skills using cosine similarity.

        Requires build_index() to have been called with an embeddings model.
        Always includes skills with always_include=True regardless of score.

        Args:
            query:  The user's input query.
            top_k:  Maximum number of skills to return (excluding always_include).

        Returns:
            List of selected Skill objects, ordered by relevance.

        Raises:
            RuntimeError: If build_index() was not called or no embeddings model.
        """
        if self._store is None:
            raise RuntimeError(
                "semantic_select() requires an embeddings model and build_index(). "
                "Either provide embeddings= to SkillLibrary() or use llm_select()."
            )

        # Always-include skills go in first
        always = [s for s in self._skills.values() if s.always_include]
        already_selected = {s.name for s in always}

        # Fetch top_k + len(always) to account for always-include overlap
        results = self._store.similarity_search(
            query, k=top_k + len(always)
        )

        selected = list(always)
        for doc in results:
            tool_name = doc.metadata.get("tool_name", "")
            if tool_name in self._skills and tool_name not in already_selected:
                selected.append(self._skills[tool_name])
                already_selected.add(tool_name)
            if len(selected) - len(always) >= top_k:
                break

        return selected

    def llm_select(
        self, query: str, llm: BaseChatModel, top_k: int = 5
    ) -> tuple[list[Skill], str]:
        """
        Select relevant skills by asking the LLM to review all descriptions.

        Use as fallback when no embedding model is available, or when
        semantic search returns low-confidence results.

        Args:
            query:  The user's input query.
            llm:    The LangChain chat model to use for selection.
            top_k:  Maximum number of skills to select.

        Returns:
            (selected_skills, reasoning)
        """
        selector_llm = llm.with_structured_output(
            SkillSelection, method="function_calling"
        )

        tool_list = "\n".join(
            f"  - {s.name}: {s.description} [category: {s.category}]"
            for s in self._skills.values()
        )

        prompt = f"""
You are a tool selector. Given a user query and a list of available tools,
select the {top_k} most relevant tools needed to answer the query.

USER QUERY:
{query}

AVAILABLE TOOLS:
{tool_list}

Select only the tools genuinely needed. Return their exact names.
""".strip()

        response = selector_llm.invoke([
            SystemMessage(content="You are a precise tool selector."),
            HumanMessage(content=prompt),
        ])
        if not isinstance(response, SkillSelection):
            raise ValueError("LLM did not return a valid SkillSelection")

        # Always-include skills
        always = [s for s in self._skills.values() if s.always_include]
        always_names = {s.name for s in always}

        selected_skills = list(always)
        for name in response.selected_tool_names:
            if name in self._skills and name not in always_names:
                selected_skills.append(self._skills[name])

        return selected_skills, response.reasoning

    def select(
        self,
        query: str,
        top_k: int = 5,
        llm: BaseChatModel | None = None,
        strategy: Literal["auto", "semantic", "llm"] = "auto",
    ) -> tuple[list[Skill], str]:
        """
        Select relevant skills using the configured strategy.

        Strategy resolution:
          "auto"     — semantic if index is built, else llm (requires llm arg)
          "semantic" — always semantic (requires embeddings and built index)
          "llm"      — always LLM-based (requires llm arg)

        Args:
            query:    The user query.
            top_k:    Maximum skills to select.
            llm:      Required for "llm" strategy or "auto" fallback.
            strategy: Which selection strategy to use.

        Returns:
            (selected_skills, selection_reasoning)
        """
        use_semantic = (
            strategy == "semantic"
            or (strategy == "auto" and self._indexed and self._store is not None)
        )

        if use_semantic:
            skills = self.semantic_select(query, top_k=top_k)
            reasoning = f"Semantic search selected {len(skills)} tools for query."
            return skills, reasoning

        if llm is None:
            raise ValueError(
                "LLM-based selection requires llm= argument. "
                "Either provide an embeddings model and call build_index(), "
                "or pass llm= to use LLM-based selection."
            )
        return self.llm_select(query, llm=llm, top_k=top_k)

    def describe(self) -> str:
        """Return a formatted summary of all registered skills."""
        if not self._skills:
            return "No skills registered."

        by_category: dict[str, list[Skill]] = {}
        for skill in self._skills.values():
            by_category.setdefault(skill.category, []).append(skill)

        lines = [f"Skill Library ({len(self._skills)} skills):"]
        for category, skills in sorted(by_category.items()):
            lines.append(f"\n  [{category}]")
            for skill in skills:
                always = " *always*" if skill.always_include else ""
                lines.append(f"    • {skill.name}{always}: {skill.description[:80]}")

        index_status = (
            "semantic index built" if self._indexed
            else "no index (LLM fallback will be used)"
        )
        lines.append(f"\n  Index: {index_status}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

class SkillAgentState(TypedDict):
    """
    State shared across nodes in the skill agent graph.

    selected_tool_names:  Names of tools selected for this specific run.
                          Stored as strings (not BaseTool) for serialization.
    selection_info:       Which strategy was used and why.
    messages:             Full conversation history.
    """
    messages:            Annotated[list, add_messages]
    selected_tool_names: list[str]  # tool names — resolved to BaseTool by nodes
    selection_info:      str        # human-readable selection summary


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_skill_agent(
    llm: BaseChatModel,
    library: SkillLibrary,
    top_k: int = 5,
    strategy: Literal["auto", "semantic", "llm"] = "auto",
    system_prompt: str = "You are a helpful assistant. Use the available tools to answer the user's question.",
) -> CompiledStateGraph:
    """
    Build and compile a Skill Library agent as a LangGraph StateGraph.

    The graph has three nodes:
      - selector_node: selects top-K tools from the library
      - agent_node:    ReAct LLM call with selected tools
      - tools_node:    executes the LLM's tool calls

    Args:
        llm:           Any LangChain BaseChatModel from get_llm().
        library:       A SkillLibrary with registered and indexed skills.
        top_k:         Maximum number of tools to select per query.
        strategy:      "auto" (semantic if indexed, else LLM),
                       "semantic", or "llm".
        system_prompt: System prompt for the ReAct agent.

    Returns:
        A compiled LangGraph CompiledStateGraph.
    """

    # ── Node: selector ────────────────────────────────────────────────────
    def selector_node(state: SkillAgentState) -> dict:
        """
        Select the most relevant tools from the library for this query.

        Reads the latest human message as the query.
        Writes selected_tools and selection_info to state.
        The agent_node and tools_node read selected_tools from state.
        """
        # Extract the user query from the last HumanMessage
        last_human = next(
            (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
            None,
        )
        # HumanMessage.content can be str | list — ensure we have a string
        raw_query = last_human.content if last_human else ""
        query = raw_query if isinstance(raw_query, str) else str(raw_query)

        selected_skills, reasoning = library.select(
            query=query,
            top_k=top_k,
            llm=llm,
            strategy=strategy,
        )

        selected_names = [s.name for s in selected_skills]

        info = (
            f"Strategy: {strategy} | Selected {len(selected_names)}/{len(library)} tools: "
            f"{selected_names} | Reason: {reasoning}"
        )

        return {
            "selected_tool_names": selected_names,
            "selection_info": info,
            "messages": [AIMessage(content=f"[selector] {info}")],
        }

    # ── Node: agent ───────────────────────────────────────────────────────
    def agent_node(state: SkillAgentState) -> dict:
        """
        Call the LLM with the selected tools only.

        Re-binds tools each call because selected_tool_names may differ per query
        when the graph is reused across multiple invocations.
        """
        selected_names: list[str] = state.get("selected_tool_names", [])
        selected_tools = library.get_tools_by_names(selected_names)
        llm_with_tools = llm.bind_tools(selected_tools) if selected_tools else llm

        # Build tool summary for system prompt context
        tool_summary = "\n".join(
            f"  - {t.name}: {t.description or ''}" for t in selected_tools
        )
        full_prompt = (
            f"{system_prompt}\n\n"
            f"Available tools for this query:\n{tool_summary or '  (none selected)'}"
        )

        def _is_selector_msg(m: AIMessage) -> bool:
            content = m.content
            return isinstance(content, str) and content.startswith("[selector]")

        messages = [SystemMessage(content=full_prompt)] + [
            m for m in state["messages"] if not (
                isinstance(m, AIMessage) and _is_selector_msg(m)
            )
        ]

        response: AIMessage = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    # ── Node: tools (dynamic) ─────────────────────────────────────────────
    def tools_node(state: SkillAgentState) -> dict:
        """
        Execute tool calls using the selected tools.

        ToolNode is instantiated per call because selected_tool_names varies.
        This ensures only selected tools can be called — not the full library.
        """
        selected_names: list[str] = state.get("selected_tool_names", [])
        selected_tools = library.get_tools_by_names(selected_names)
        tool_node = ToolNode(selected_tools)
        return tool_node.invoke(state)

    # ── Routing ───────────────────────────────────────────────────────────
    def should_continue(state: SkillAgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "__end__"

    # ── Assemble graph ────────────────────────────────────────────────────
    graph = StateGraph(SkillAgentState)

    graph.add_node("selector", selector_node)
    graph.add_node("agent",    agent_node)
    graph.add_node("tools",    tools_node)

    graph.add_edge(START,      "selector")
    graph.add_edge("selector", "agent")

    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "__end__": END},
    )
    graph.add_edge("tools", "agent")

    return graph.compile(checkpointer=MemorySaver())


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SkillAgentResult:
    """
    Final output of the skill agent.

    Attributes:
        user_input:     Original user query.
        response:       Agent's final answer.
        selected_tools: Names of tools selected for this query.
        tools_used:     Names of tools actually called during the run.
        selection_info: Selection strategy and reasoning.
        total_skills:   Total skills in the library (for context).
    """
    user_input:     str
    response:       str
    selected_tools: list[str]
    tools_used:     list[str]
    selection_info: str
    total_skills:   int


# ---------------------------------------------------------------------------
# Runner helper
# ---------------------------------------------------------------------------

def run_skill_agent(
    graph: CompiledStateGraph,
    library: SkillLibrary,
    user_input: str,
    thread_id: str = "default",
) -> SkillAgentResult:
    """
    Run the skill agent for a single user query.

    Args:
        graph:      Compiled graph from build_skill_agent().
        library:    The SkillLibrary (used for total_skills count).
        user_input: The user's question.
        thread_id:  Conversation thread for MemorySaver checkpointing.

    Returns:
        SkillAgentResult with response, selected tools, and metadata.
    """
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    inputs = {
        "messages":            [HumanMessage(content=user_input)],
        "selected_tool_names": [],
        "selection_info":      "",
    }

    result = graph.invoke(inputs, config=config)
    messages = result.get("messages", [])

    # Final AI response - filter out selector messages
    def _is_user_facing(m: AIMessage) -> bool:
        content = m.content
        if isinstance(content, str):
            return not content.startswith("[selector]")
        return True  # list content is not a selector message

    final_ai = next(
        (m for m in reversed(messages)
         if isinstance(m, AIMessage) and _is_user_facing(m)),
        None,
    )
    raw_content = final_ai.content if final_ai else ""
    response_text = raw_content if isinstance(raw_content, str) else str(raw_content)

    # Tools actually called (from ToolMessages)
    from langchain_core.messages import ToolMessage
    tools_used = list({
        m.name for m in messages
        if isinstance(m, ToolMessage) and hasattr(m, "name") and m.name
    })

    # Selected tools from state (already stored as names)
    selected_names: list[str] = result.get("selected_tool_names", [])

    selection_info = result.get("selection_info", "")

    return SkillAgentResult(
        user_input=user_input,
        response=response_text,
        selected_tools=selected_names,
        tools_used=tools_used,
        selection_info=selection_info,
        total_skills=len(library),
    )