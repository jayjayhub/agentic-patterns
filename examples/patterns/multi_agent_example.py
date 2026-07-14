"""
examples/patterns/multi_agent_example.py
==========================================
Runnable example for Pattern 4: Multi-Agent Orchestrator.

WHAT THIS EXAMPLE DOES
-----------------------
Demonstrates three tasks that showcase dynamic routing:

  1. CODE TASK     — requires code_agent (write + execute Python)
  2. RESEARCH TASK — requires research_agent (knowledge question)
  3. MIXED TASK    — requires both research_agent and code_agent
                     (supervisor routes to multiple specialists)

HOW TO RUN
----------
  # From the project root
  uv run python examples/patterns/multi_agent_example.py

  # Specific task
  uv run python examples/patterns/multi_agent_example.py --task code
  uv run python examples/patterns/multi_agent_example.py --task research
  uv run python examples/patterns/multi_agent_example.py --task mixed

  # Use same model for both supervisor and workers
  uv run python examples/patterns/multi_agent_example.py --no-tiering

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
from agentic_patterns.patterns.multi_agent import (
    MultiAgentResult,
    build_multi_agent,
    run_multi_agent,
)

console = Console()

# ---------------------------------------------------------------------------
# Example tasks — each designed to route to different specialist(s)
# ---------------------------------------------------------------------------

TASKS = {
    "code": (
        "Write a Python function called is_prime(n) that checks if a number is prime. "
        "Then execute it for n=2, n=17, n=25, and n=100 and print the results."
    ),
    "research": (
        "Explain the difference between concurrency and parallelism in Python. "
        "Include when to use threading vs multiprocessing vs asyncio."
    ),
    "mixed": (
        "First explain what the Sieve of Eratosthenes algorithm is and how it works. "
        "Then write and execute Python code that implements it to find all prime numbers up to 50."
    ),
}


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def print_result(result: MultiAgentResult) -> None:
    """Print a structured summary of the MultiAgentResult."""

    # Agent calls table
    if result.agent_calls:
        table = Table(title="Specialist Calls", show_lines=True)
        table.add_column("#",           width=4,  style="dim")
        table.add_column("Specialist",  width=12)
        table.add_column("Instruction", width=36)
        table.add_column("Status",      width=8)
        table.add_column("Output",      width=36)

        for i, call in enumerate(result.agent_calls, 1):
            status = "[green]OK[/green]" if call.success else "[red]FAIL[/red]"
            output = call.output[:80].replace("\n", " ")
            table.add_row(str(i), call.agent, call.instruction[:60], status, output)

        console.print(table)

    # Summary panel
    summary = (
        f"[bold]Final Answer:[/bold]\n{result.final_answer}\n\n"
        f"[dim]Iterations: {result.iterations}  |  "
        f"Specialists called: {len(result.agent_calls)}  |  "
        f"Agents used: {', '.join(sorted({c.agent for c in result.agent_calls})) or 'none'}  |  "
        f"Success: {result.success}[/dim]"
    )
    border = "green" if result.success else "yellow"
    console.print(Panel(summary, border_style=border))


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_task(
    task_name: str,
    task: str,
    provider: str,
    model: str | None,
    no_tiering: bool,
) -> None:
    """Build the orchestrator, run a task, and display the result."""

    console.print(Rule(f"[bold]Task: {task_name.upper()}[/bold]"))
    console.print(Panel(task, title="Goal", border_style="blue"))

    if no_tiering:
        supervisor_llm = get_llm(provider, model=model)
        worker_llm     = supervisor_llm
        console.print(f"\n[dim]Provider: {provider} | Same model for supervisor and workers[/dim]")
    else:
        # Model tiering: capable supervisor, cheaper workers
        if provider == "anthropic":
            supervisor_llm = get_llm("anthropic", model="claude-sonnet-4-6")
            worker_llm     = get_llm("anthropic", model="claude-haiku-4-5-20251001")
            console.print("\n[dim]Supervisor: claude-sonnet-4-6 | Workers: claude-haiku-4-5-20251001[/dim]")
        else:
            supervisor_llm = get_llm(provider, model=model)
            worker_llm     = supervisor_llm
            console.print(f"\n[dim]Provider: {provider} | model tiering not applied[/dim]")

    graph = build_multi_agent(supervisor_llm, worker_llm, max_iterations=6)

    result = run_multi_agent(
        graph,
        task=task,
        thread_id=f"example-ma-{task_name}",
        verbose=True,
    )

    print_result(result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-Agent Orchestrator — runnable example"
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "anthropic", "openai"],
        default="anthropic",
        help="LLM provider (default: anthropic)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model override (used when --no-tiering is set)",
    )
    parser.add_argument(
        "--task",
        choices=["code", "research", "mixed", "all"],
        default="all",
        help="Which task to run (default: all)",
    )
    parser.add_argument(
        "--no-tiering",
        action="store_true",
        help="Use the same model for supervisor and workers (disables model tiering)",
    )
    args = parser.parse_args()

    console.print(
        Panel(
            "[bold]Pattern 4: Multi-Agent Orchestrator[/bold]\n"
            "[dim]Supervisor dynamically routes to specialist agents "
            "(code / math / research) based on the task content.[/dim]",
            border_style="cyan",
        )
    )

    tasks_to_run = (
        list(TASKS.items()) if args.task == "all"
        else [(args.task, TASKS[args.task])]
    )

    for task_name, task in tasks_to_run:
        try:
            run_task(task_name, task, args.provider, args.model, args.no_tiering)
        except Exception as e:
            console.print(f"[red]Error running task '{task_name}': {e}[/red]")
            raise

    console.print(Rule("[bold green]Example complete[/bold green]"))
    console.print(
        "\n[dim]Next steps:[/dim]\n"
        "  - Add a new specialist by adding a node to build_multi_agent()\n"
        "  - Try --no-tiering to compare routing accuracy with a single model\n"
        "  - See docs/04-multi-agent.md for full documentation\n"
    )


if __name__ == "__main__":
    main()