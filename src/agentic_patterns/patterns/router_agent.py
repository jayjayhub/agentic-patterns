"""
src/agentic_patterns/patterns/router_agent.py
==============================================
Pattern 6: Router / Dispatcher

VERSIONS USED
-------------
  langgraph       >= 0.3.0
  langchain-core  >= 0.3.0
  pydantic        >= 2.0.0
  Python          >= 3.11

WHAT IS THE ROUTER PATTERN?
-----------------------------
A single LLM call classifies the user input into one of N predefined
intents, then dispatches to the matching handler — a function, prompt
chain, or agent. No loop, no tools, no planning. Just:

  classify → dispatch → respond

This is the right pattern when:
  - You have clearly separated intents (billing, technical, refund, etc.)
  - Each intent has a different response strategy
  - You want to avoid spinning up a full agent loop for every request
  - Latency and cost matter (one classify call + one handler call)

HOW THIS DIFFERS FROM MULTI-AGENT
-----------------------------------
  multi_agent.py  — supervisor dynamically routes mid-task, multiple hops,
                    specialists have tools, state accumulates across hops
  router_agent.py — single classification call, one dispatch, one response,
                    no state between hops, handlers are lightweight chains

DEPRECATED ALTERNATIVES
-------------------------
  LLMRouterChain    — deprecated in LangChain 0.2
  MultiPromptChain  — deprecated in LangChain 0.2
  RunnableBranch    — still works but verbose; structured output + StateGraph
                      is cleaner and more explicit

MODERN APPROACH
----------------
  1. Classifier LLM: with_structured_output(RouteDecision) classifies intent
  2. Handler registry: dict mapping intent name → handler function
  3. StateGraph: two nodes (classify → dispatch) with conditional routing
  4. Handlers: plain Python functions or LCEL chains — no agent overhead

BUILT-IN ROUTES (customisable)
--------------------------------
  "technical"  — technical / how-to questions
  "billing"    — pricing, payment, subscription questions
  "general"    — anything that doesn't match a specific intent
  "out_of_scope" — off-topic requests the system should decline

GRAPH STRUCTURE
---------------
  [START]
     |
  [classify]   one LLM call → RouteDecision (intent + confidence + reasoning)
     |
  conditional edge → handler node by intent name
     |
  [technical_handler | billing_handler | general_handler | out_of_scope_handler]
     |
  [END]

PUBLIC API
----------
  build_router(llm, routes, fallback_route) -> CompiledStateGraph
  run_router(graph, user_input, thread_id)  -> RouterResult
  Route         — dataclass defining a single route (name, description, handler)
  RouterResult  — result container with response, intent, confidence, reasoning
"""

from dataclasses import dataclass, field
from typing import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


# ---------------------------------------------------------------------------
# Route definition
# ---------------------------------------------------------------------------

@dataclass
class Route:
    """
    A single route in the router's dispatch table.

    Attributes:
        name:        Unique identifier used in RouteDecision and the graph.
                     Must be a valid Python identifier (no spaces or dashes).
        description: Plain English description of what inputs this route handles.
                     The classifier LLM reads this to decide which route fits.
        handler:     Function that takes (user_input: str, llm: BaseChatModel)
                     and returns a plain string response.
                     Keep handlers lightweight — they are not full agents.
        system_prompt: Optional system prompt injected into the handler's LLM call.
                       Ignored if the handler doesn't use the llm argument.
    """
    name:          str
    description:   str
    handler:       Callable[[str, BaseChatModel], str]
    system_prompt: str = ""


# ---------------------------------------------------------------------------
# Structured output schema
# ---------------------------------------------------------------------------

class RouteDecision(BaseModel):
    """
    Classifier LLM output — which route best matches the user input.

    intent:     The matched route name. Must exactly match one of the
                registered route names, or "fallback" if nothing fits.
    confidence: How confident the classifier is (0.0 to 1.0).
    reasoning:  One sentence explaining why this intent was chosen.
                Useful for debugging and LangSmith traces.
    """
    intent:     str   = Field(description="The matched route name.")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score 0.0-1.0.")
    reasoning:  str   = Field(description="One sentence explaining the routing decision.")


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class RouterResult:
    """
    Final output of the router.

    Attributes:
        user_input:  The original user input.
        intent:      The classified intent name.
        confidence:  Classifier confidence score.
        reasoning:   Why the classifier chose this intent.
        response:    The handler's response text.
        handler_name: Which handler produced the response.
    """
    user_input:   str
    intent:       str
    confidence:   float
    reasoning:    str
    response:     str
    handler_name: str


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

class RouterState(TypedDict):
    """Shared state flowing through classify → dispatch nodes."""
    user_input:   str
    intent:       str
    confidence:   float
    reasoning:    str
    response:     str
    handler_name: str


# ---------------------------------------------------------------------------
# Built-in handler factory
# ---------------------------------------------------------------------------

def _make_llm_handler(system_prompt: str) -> Callable[[str, BaseChatModel], str]:
    """
    Factory that creates a simple LLM handler with a given system prompt.

    This is the default handler type — one LLM call with a focused system
    prompt. For more complex handlers, write your own function and pass it
    as Route.handler.

    Args:
        system_prompt: Instruction that defines the handler's persona/scope.

    Returns:
        A handler function: (user_input, llm) -> str
    """
    def handler(user_input: str, llm: BaseChatModel) -> str:
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_input),
        ]
        response = llm.invoke(messages)
        return response.content if hasattr(response, "content") else str(response)
    return handler


# ---------------------------------------------------------------------------
# Default routes
# ---------------------------------------------------------------------------

def default_routes() -> list[Route]:
    """
    Return a sensible set of default routes for a customer-facing assistant.

    Override or extend these when calling build_router():
      routes = default_routes()
      routes.append(Route(name="returns", description="...", handler=my_fn))
      graph = build_router(llm, routes=routes)
    """
    return [
        Route(
            name="technical",
            description=(
                "Technical questions, how-to guides, troubleshooting, "
                "error messages, code help, integrations, and API usage."
            ),
            handler=_make_llm_handler(
                "You are a precise technical support specialist. "
                "Answer the user's technical question clearly and concisely. "
                "Use bullet points or numbered steps when listing instructions."
            ),
        ),
        Route(
            name="billing",
            description=(
                "Questions about pricing, payments, subscriptions, invoices, "
                "refunds, account charges, and billing history."
            ),
            handler=_make_llm_handler(
                "You are a friendly billing support specialist. "
                "Answer the user's billing question clearly. "
                "Be empathetic if they have a complaint. "
                "Do not invent specific pricing — acknowledge if you need to check."
            ),
        ),
        Route(
            name="general",
            description=(
                "General questions, product information, company background, "
                "feature requests, and queries that don't fit technical or billing."
            ),
            handler=_make_llm_handler(
                "You are a helpful general-purpose assistant. "
                "Answer the user's question in a friendly, concise way."
            ),
        ),
        Route(
            name="out_of_scope",
            description=(
                "Off-topic requests unrelated to the product or service: "
                "personal advice, politics, entertainment, weather, etc."
            ),
            handler=lambda user_input, llm: (
                "I'm here to help with technical questions, billing, and "
                "product information. For this type of request, I'd recommend "
                "using a general-purpose assistant. Is there something about "
                "our product I can help you with?"
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_router(
    llm: BaseChatModel,
    routes: list[Route] | None = None,
    fallback_route: str = "general",
) -> CompiledStateGraph:
    """
    Build and compile a Router / Dispatcher as a LangGraph StateGraph.

    The graph has exactly two node types:
      1. classify_node  — one LLM call that returns a RouteDecision
      2. handler nodes  — one node per route, each runs its handler function

    Args:
        llm:            Any LangChain BaseChatModel from get_llm().
        routes:         List of Route objects. Defaults to default_routes().
        fallback_route: Route name to use when the classifier returns an
                        unknown intent or confidence is very low.
                        Must be one of the route names in the routes list.

    Returns:
        A compiled LangGraph CompiledStateGraph.
    """
    resolved_routes = routes if routes is not None else default_routes()
    route_map = {r.name: r for r in resolved_routes}

    # Validate fallback
    if fallback_route not in route_map:
        raise ValueError(
            f"fallback_route '{fallback_route}' not found in routes. "
            f"Valid names: {list(route_map.keys())}"
        )

    # Build the classifier system prompt dynamically from route descriptions
    route_descriptions = "\n".join(
        f"  {r.name}: {r.description}" for r in resolved_routes
    )
    classifier_system = f"""
You are an intent classifier. Classify the user's input into exactly one of
these intents based on their descriptions:

{route_descriptions}

Rules:
- Choose the single best matching intent.
- If the input does not clearly match any intent, use "{fallback_route}".
- Set confidence to how certain you are (0.0 = unsure, 1.0 = certain).
- Explain your choice in one sentence.
""".strip()

    # Pre-bind structured output classifier
    classifier_llm = llm.with_structured_output(
        RouteDecision, method="function_calling"
    )

    # ── Node: classify ────────────────────────────────────────────────────
    def classify_node(state: RouterState) -> dict:
        """
        Single LLM call to classify the user input into one of the routes.
        Returns intent, confidence, and reasoning — no handler logic here.
        """
        messages = [
            SystemMessage(content=classifier_system),
            HumanMessage(content=state["user_input"]),
        ]
        try:
            decision = classifier_llm.invoke(messages)
        except Exception as e:
            # Structured output failed (common with some Ollama models)
            # Fall back gracefully instead of crashing
            return {
                "intent":     fallback_route,
                "confidence": 0.0,
                "reasoning":  f"Classification failed: {e}. Using fallback route.",
            }

        if not isinstance(decision, RouteDecision):
            # LLM returned unexpected type
            return {
                "intent":     fallback_route,
                "confidence": 0.0,
                "reasoning":  "LLM did not return valid RouteDecision. Using fallback route.",
            }

        # Fall back if the classified intent is not in our registry
        intent = decision.intent if decision.intent in route_map else fallback_route

        return {
            "intent":    intent,
            "confidence": decision.confidence,
            "reasoning":  decision.reasoning,
        }

    # ── Handler node factory ──────────────────────────────────────────────
    def _make_handler_node(route: Route) -> Callable:
        """
        Create a graph node function for a specific route's handler.

        Each handler node:
          1. Calls route.handler(user_input, llm)
          2. Stores the response and handler name in state
        """
        def handler_node(state: RouterState) -> dict:
            response = route.handler(state["user_input"], llm)
            return {
                "response":     response,
                "handler_name": route.name,
            }
        handler_node.__name__ = f"{route.name}_handler"
        return handler_node

    # ── Routing function ──────────────────────────────────────────────────
    def route_to_handler(state: RouterState) -> str:
        """Read the classified intent and return the matching node name."""
        intent = state.get("intent", fallback_route)
        if intent not in route_map:
            return f"{fallback_route}_handler"
        return f"{intent}_handler"

    # ── Assemble graph ────────────────────────────────────────────────────
    graph = StateGraph(RouterState)

    # Add the classifier node
    graph.add_node("classify", classify_node)

    # Add one handler node per route
    handler_node_names = {}
    for route in resolved_routes:
        node_name = f"{route.name}_handler"
        graph.add_node(node_name, _make_handler_node(route))
        handler_node_names[route.name] = node_name

    # Entry point
    graph.add_edge(START, "classify")

    # Conditional dispatch from classify to the matching handler
    graph.add_conditional_edges(
        "classify",
        route_to_handler,
        {name: name for name in handler_node_names.values()},
    )

    # All handlers go directly to END
    for node_name in handler_node_names.values():
        graph.add_edge(node_name, END)

    return graph.compile(checkpointer=MemorySaver())


# ---------------------------------------------------------------------------
# Runner helper
# ---------------------------------------------------------------------------

def run_router(
    graph: CompiledStateGraph,
    user_input: str,
    thread_id: str = "default",
) -> RouterResult:
    """
    Run the router for a single user input.

    Args:
        graph:      Compiled graph from build_router().
        user_input: The user's message to classify and respond to.
        thread_id:  Conversation thread for MemorySaver checkpointing.

    Returns:
        RouterResult with the response, classified intent, and metadata.
    """
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    initial_state: RouterState = {
        "user_input":   user_input,
        "intent":       "",
        "confidence":   0.0,
        "reasoning":    "",
        "response":     "",
        "handler_name": "",
    }

    result = graph.invoke(initial_state, config=config)

    return RouterResult(
        user_input=user_input,
        intent=result.get("intent", ""),
        confidence=result.get("confidence", 0.0),
        reasoning=result.get("reasoning", ""),
        response=result.get("response", ""),
        handler_name=result.get("handler_name", ""),
    )