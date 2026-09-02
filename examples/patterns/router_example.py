"""
examples/patterns/router_example.py
=====================================
Runnable example for Pattern 6: Router / Dispatcher.

WHAT THIS EXAMPLE DOES
-----------------------
Sends a batch of test inputs through the router and shows which intent
each was classified as, with confidence score and the handler's response.

Demonstrates:
  1. Default routes (technical, billing, general, out_of_scope)
  2. A custom "returns" route added to the default set
  3. Confidence scores and reasoning for each classification

HOW TO RUN
----------
  uv run python examples/patterns/router_example.py
  uv run python examples/patterns/router_example.py --provider openai
  uv run python examples/patterns/router_example.py --provider ollama
  uv run python examples/patterns/router_example.py --interactive

PREREQUISITES
-------------
  - .env file with ANTHROPIC_API_KEY (or Ollama running locally)
  - uv sync --group dev
"""

import argparse
import os
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

load_dotenv(override=True)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.router_agent import (
    Route,
    RouterResult,
    build_router,
    default_routes,
    run_router,
)

console = Console()

# ---------------------------------------------------------------------------
# Test inputs — one per expected intent
# ---------------------------------------------------------------------------

TEST_INPUTS = [
    ("I'm getting a 500 error when calling the /users endpoint. How do I debug it?",   "technical"),
    ("Why was I charged $49 instead of $29 this month?",                                "billing"),
    ("What features are included in the Pro plan?",                                     "general"),
    ("Can you recommend a good Italian restaurant near me?",                            "out_of_scope"),
    ("I want to return the item I ordered three days ago.",                             "returns"),
]


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

INTENT_COLORS = {
    "technical":   "cyan",
    "billing":     "yellow",
    "general":     "green",
    "out_of_scope": "dim",
    "returns":     "magenta",
}


def print_result(result: RouterResult, expected: str) -> None:
    color   = INTENT_COLORS.get(result.intent, "white")
    correct = "✓" if result.intent == expected else "✗"
    console.print(
        f"\n[dim]Input:[/dim] {result.user_input[:80]}"
    )
    console.print(
        f"[{color}]{correct} Intent: {result.intent}[/{color}]  "
        f"[dim]confidence: {result.confidence:.0%}[/dim]  "
        f"[dim]{result.reasoning}[/dim]"
    )
    console.print(Panel(result.response[:300], border_style=color, padding=(0, 1)))


def print_summary(results: list[tuple[RouterResult, str]]) -> None:
    table = Table(title="Routing Summary", show_lines=True)
    table.add_column("Input",          width=40)
    table.add_column("Expected",       width=14)
    table.add_column("Got",            width=14)
    table.add_column("Confidence",     width=12)
    table.add_column("Correct?",       width=9)

    for result, expected in results:
        color   = INTENT_COLORS.get(result.intent, "white")
        correct = "[green]Yes[/green]" if result.intent == expected else "[red]No[/red]"
        table.add_row(
            result.user_input[:50],
            expected,
            f"[{color}]{result.intent}[/{color}]",
            f"{result.confidence:.0%}",
            correct,
        )
    console.print(table)

    total   = len(results)
    correct = sum(1 for r, e in results if r.intent == e)
    console.print(f"\n[bold]Accuracy: {correct}/{total} ({correct/total:.0%})[/bold]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_batch(provider: str, model: str | None) -> None:
    """Run all test inputs through the router and print a summary."""
    console.print(Panel(
        "[bold]Pattern 6: Router / Dispatcher[/bold]\n"
        "[dim]One classify call → dispatch to the right handler.[/dim]",
        border_style="cyan",
    ))

    llm = get_llm(provider, model=model)

    # Add a custom "returns" route on top of the defaults
    routes = default_routes() + [
        Route(
            name="returns",
            description="Questions about returning products, refunds, and exchanges.",
            handler=lambda q, llm: (
                "To return a product, visit our returns portal at returns.example.com "
                "within 30 days of purchase. You'll need your order number."
            ),
        )
    ]

    graph = build_router(llm, routes=routes)
    console.print(f"[dim]Provider: {provider}  |  Routes: {[r.name for r in routes]}[/dim]\n")

    results = []
    for user_input, expected in TEST_INPUTS:
        result = run_router(graph, user_input, thread_id=f"batch-{expected}")
        print_result(result, expected)
        results.append((result, expected))

    console.print(Rule("[bold]Summary[/bold]"))
    print_summary(results)


def run_interactive(provider: str, model: str | None) -> None:
    """Interactive mode — type your own inputs."""
    console.print(Panel(
        "[bold]Pattern 6: Router (Interactive)[/bold]\n"
        "[dim]Type any input. The router will classify it and respond.[/dim]",
        border_style="cyan",
    ))

    llm    = get_llm(provider, model=model)
    routes = default_routes() + [
        Route(
            name="returns",
            description="Questions about returning products, refunds, and exchanges.",
            handler=lambda q, llm: (
                "To return a product, visit our returns portal at returns.example.com "
                "within 30 days of purchase."
            ),
        )
    ]
    graph = build_router(llm, routes=routes)

    console.print(f"[dim]Routes: {[r.name for r in routes]}[/dim]")
    console.print("[dim]Type 'quit' to exit.[/dim]\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        result = run_router(graph, user_input, thread_id="interactive")
        color = INTENT_COLORS.get(result.intent, "white")
        console.print(
            f"[{color}][{result.intent} {result.confidence:.0%}][/{color}] "
            f"{result.response}\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Router / Dispatcher — runnable example")
    parser.add_argument("--provider", choices=["ollama", "anthropic", "openai"], default="ollama")
    parser.add_argument("--model", default="laguna-xs-2.1:nvfp4")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    args = parser.parse_args()

    if args.interactive:
        run_interactive(args.provider, args.model)
    else:
        run_batch(args.provider, args.model)

    console.print(Rule("[bold green]Example complete[/bold green]"))
    console.print(
        "\n[dim]Next steps:[/dim]\n"
        "  - Add custom routes via routes=default_routes() + [Route(...)]\n"
        "  - Replace handler lambdas with full agent calls for complex intents\n"
        "  - See docs/06-router-agent.md for full documentation\n"
    )


if __name__ == "__main__":
    main()