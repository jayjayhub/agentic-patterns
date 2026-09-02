"""
examples/patterns/plan_execute_example.py
==================================
Runnable example for Pattern 3: Plan-and-Execute Agent.

WHAT THIS EXAMPLE DOES
-----------------------
Demonstrates two real-world use cases for the Plan-and-Execute pattern:

  1. CODE TASK   — write, execute, and verify a Python sorting algorithm
  2. MATH TASK   — solve a multi-step word problem using code execution

Both tasks require multiple ordered steps, making them a good fit for
Plan-and-Execute over a simple ReAct agent.

HOW TO RUN
----------
  # From the project root
  uv run python examples/patterns/plan_execute_example.py

  # Choose a specific provider
  uv run python examples/patterns/plan_execute_example.py --provider anthropic
  uv run python examples/patterns/plan_execute_example.py --provider ollama

  # Choose a specific task
  uv run python examples/patterns/plan_execute_example.py --task code
  uv run python examples/patterns/plan_execute_example.py --task math

  # Run both tasks
  uv run python examples/patterns/plan_execute_example.py --task all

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
from rich.table import Table
from rich.rule import Rule

load_dotenv(override=True)

# Allow running from the project root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..","src"))

from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.plan_execute_agent import (
    PlanExecuteResult,
    build_plan_execute_agent,
    run_plan_execute_agent,
)

console = Console()

# ---------------------------------------------------------------------------
# Example tasks
# ---------------------------------------------------------------------------

TASKS = {
    "code": (
        "Write a Python function called merge_sort(arr) that implements the merge sort "
        "algorithm. Then execute it with the input [5, 2, 8, 1, 9, 3] and print the "
        "sorted result. Finally verify the output is correct."
    ),
    "math": (
        "A store sells apples for $0.50 each and oranges for $0.75 each. "
        "A customer buys 12 apples and 8 oranges. Write and execute Python code to: "
        "1) calculate the total cost, 2) calculate the cost if there is a 15% discount, "
        "3) calculate how many apples the customer could buy with the discounted amount."
    ),
}


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def print_result(result: PlanExecuteResult) -> None:
    """Print a structured summary of the PlanExecuteResult."""

    # Initial plan
    console.print("\n[bold cyan]Initial Plan[/bold cyan]")
    for i, step in enumerate(result.initial_plan, 1):
        console.print(f"  [dim]{i}.[/dim] {step}")

    # Completed steps table
    console.print()
    table = Table(title="Completed Steps", show_lines=True)
    table.add_column("#",       width=4,  style="dim")
    table.add_column("Step",    width=40)
    table.add_column("Status",  width=8)
    table.add_column("Output",  width=40)

    for i, step in enumerate(result.completed_steps, 1):
        status = "[green]OK[/green]" if step.success else "[red]FAIL[/red]"
        output = step.output[:80].replace("\n", " ")
        table.add_row(str(i), step.step[:80], status, output)

    console.print(table)

    # Summary panel
    summary = (
        f"[bold]Final Answer:[/bold]\n{result.final_answer}\n\n"
        f"[dim]Replans: {result.replans}  |  "
        f"Steps completed: {len(result.completed_steps)}  |  "
        f"Success: {result.success}[/dim]"
    )
    border = "green" if result.success else "yellow"
    console.print(Panel(summary, border_style=border))


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_task(task_name: str, task: str, provider: str, model: str | None) -> None:
    """Build the agent, run a single task, and display the result."""

    console.print(Rule(f"[bold]Task: {task_name.upper()}[/bold]"))
    console.print(Panel(task, title="Goal", border_style="blue"))

    console.print(f"\n[dim]Provider: {provider}  |  Building agent...[/dim]")

    llm   = get_llm(provider, model=model)
    graph = build_plan_execute_agent(llm, max_replans=3)

    result = run_plan_execute_agent(
        graph,
        goal=task,
        thread_id=f"example-{task_name}",
        verbose=True,
    )

    print_result(result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plan-and-Execute Agent — runnable example"
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "anthropic", "openai"],
        default="ollama",
        help="LLM provider to use (default: ollama)",
    )
    parser.add_argument(
        "--model",
        default="laguna-xs-2.1:nvfp4",
        help="Model override (e.g. claude-haiku-4-5-20251001, gpt-4o-mini)",
    )
    parser.add_argument(
        "--task",
        choices=["code", "math", "all"],
        default="all",
        help="Which example task to run (default: all)",
    )
    args = parser.parse_args()

    console.print(
        Panel(
            "[bold]Pattern 3: Plan-and-Execute Agent[/bold]\n"
            "[dim]Planner decomposes the goal → Executor runs each step → "
            "Replanner reviews and decides to continue or finish[/dim]",
            border_style="cyan",
        )
    )

    tasks_to_run = (
        list(TASKS.items()) if args.task == "all"
        else [(args.task, TASKS[args.task])]
    )

    for task_name, task in tasks_to_run:
        try:
            run_task(task_name, task, args.provider, args.model)
        except Exception as e:
            console.print(f"[red]Error running task '{task_name}': {e}[/red]")
            raise

    console.print(Rule("[bold green]Example complete[/bold green]"))
    console.print(
        "\n[dim]Next steps:[/dim]\n"
        "  - Add your own task to TASKS dict above\n"
        "  - Add custom @tool functions via build_plan_execute_agent(llm, tools=[...])\n"
        "  - See docs/03-plan-execute-agent.md for full documentation\n"
    )


if __name__ == "__main__":
    main()