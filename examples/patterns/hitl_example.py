"""
examples/patterns/hitl_example.py
=====================================
Runnable example for Pattern 5: Human-in-the-Loop Agent.

WHAT THIS EXAMPLE DOES
-----------------------
Demonstrates conditional interrupts with three modes:

  interactive  — real stdin/stdout approval (default)
                 You approve / reject / edit each risky action.

  auto-approve — programmatic callback that always approves.
                 Good for seeing the full flow without manual input.

  auto-reject  — rejects the first interrupt then approves.
                 Shows the replan-on-rejection flow.

HOW TO RUN
----------
  uv run python examples/patterns/hitl_example.py                      # interactive
  uv run python examples/patterns/hitl_example.py --mode auto-approve  # no input needed
  uv run python examples/patterns/hitl_example.py --mode auto-reject   # shows replanning
  uv run python examples/patterns/hitl_example.py --threshold HIGH     # fewer interrupts
  uv run python examples/patterns/hitl_example.py --provider ollama    # local model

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
from agentic_patterns.patterns.hitl_agent import (
    ApprovalDecision,
    ApprovalRequest,
    HitlResult,
    build_hitl_agent,
    cli_approval_callback,
    run_hitl_agent,
)

console = Console()

TASK = (
    "Write a Python function called safe_divide(a, b) that handles division by zero. "
    "Then execute it with a=10, b=2 and a=10, b=0 to verify both cases work."
)


# ---------------------------------------------------------------------------
# Programmatic callbacks
# ---------------------------------------------------------------------------

def auto_approve_callback(request: ApprovalRequest) -> ApprovalDecision:
    console.print(f"\n[dim][AUTO-APPROVE] [{request.risk_level}] {request.action}[/dim]")
    return ApprovalDecision(approved=True, justification="Auto-approved for demo.")


def auto_reject_once_callback(request: ApprovalRequest) -> ApprovalDecision:
    if not getattr(auto_reject_once_callback, "_rejected", False):
        auto_reject_once_callback._rejected = True
        console.print(f"\n[dim][AUTO-REJECT] [{request.risk_level}] {request.action}[/dim]")
        return ApprovalDecision(
            approved=False,
            feedback="Rejected to show replanning. Please try a safer approach.",
        )
    console.print(f"\n[dim][AUTO-APPROVE] [{request.risk_level}] {request.action}[/dim]")
    return ApprovalDecision(approved=True)


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def print_result(result: HitlResult) -> None:
    if result.audit_trail:
        table = Table(title="Audit Trail", show_lines=True)
        table.add_column("#",        width=4,  style="dim")
        table.add_column("Risk",     width=10)
        table.add_column("Decision", width=14)
        table.add_column("Action",   width=32)
        table.add_column("Output",   width=32)

        risk_colors     = {"LOW": "green", "MEDIUM": "yellow", "HIGH": "red", "CRITICAL": "bold red"}
        decision_colors = {"auto_approved": "dim green", "approved": "green", "edited": "cyan", "rejected": "red"}

        for i, entry in enumerate(result.audit_trail, 1):
            rc = risk_colors.get(entry.risk_level, "white")
            dc = decision_colors.get(entry.decision, "white")
            table.add_row(
                str(i),
                f"[{rc}]{entry.risk_level}[/{rc}]",
                f"[{dc}]{entry.decision}[/{dc}]",
                entry.action[:60],
                entry.output[:60].replace("\n", " "),
            )
        console.print(table)

    summary = (
        f"[bold]Final Answer:[/bold]\n{result.final_answer}\n\n"
        f"[dim]Iterations: {result.iterations}  |  "
        f"Human interrupts: {result.interrupts}  |  "
        f"Success: {result.success}[/dim]"
    )
    console.print(Panel(summary, border_style="green" if result.success else "yellow"))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="HITL Agent — runnable example")
    parser.add_argument("--provider", choices=["ollama", "anthropic", "openai"], default="ollama")
    parser.add_argument("--model", default="qwen3.8:27b-mlx")
    parser.add_argument("--mode", choices=["interactive", "auto-approve", "auto-reject"], default="interactive")
    parser.add_argument("--threshold", choices=["LOW", "MEDIUM", "HIGH", "CRITICAL"], default="MEDIUM")
    args = parser.parse_args()

    callback = {
        "interactive":  cli_approval_callback,
        "auto-approve": auto_approve_callback,
        "auto-reject":  auto_reject_once_callback,
    }[args.mode]

    console.print(Panel(
        "[bold]Pattern 5: Human-in-the-Loop Agent[/bold]\n"
        f"[dim]Actions at [{args.threshold}] risk or above require human approval.[/dim]",
        border_style="cyan",
    ))
    console.print(f"[dim]Mode: {args.mode}  |  Threshold: {args.threshold}[/dim]\n")
    console.print(Panel(TASK, title="Goal", border_style="blue"))

    llm   = get_llm(args.provider, model=args.model)
    graph = build_hitl_agent(llm, risk_threshold=args.threshold, max_iterations=6)

    result = run_hitl_agent(
        graph, goal=TASK,
        thread_id=f"hitl-example-{args.mode}",
        approval_callback=callback,
        verbose=True,
    )

    console.print(Rule("[bold]Result[/bold]"))
    print_result(result)
    console.print(Rule("[bold green]Example complete[/bold green]"))
    console.print(
        "\n[dim]Next steps:[/dim]\n"
        "  - Try --mode interactive to approve actions manually\n"
        "  - Try --threshold HIGH to interrupt only on high-risk actions\n"
        "  - Replace cli_approval_callback with a Slack/web handler in production\n"
        "  - See docs/05-hitl-agent.md for full documentation\n"
    )


if __name__ == "__main__":
    main()