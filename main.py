"""
main.py
=======
Root-level entry point for the agentic-patterns project.

Run this to verify your environment is set up correctly and get a
quick summary of which providers are available.

Usage:
  python main.py
  python main.py --provider anthropic
  python main.py --provider ollama --model llama3.1
"""

import argparse
import os
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv(override=True)

# Ensure agentic_patterns is importable when running from project root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from agentic_patterns.core.llm import DEFAULTS, VALID_PROVIDERS, get_llm

console = Console()

SMOKE_PROMPT = "Reply with exactly one word: Confirmed"


def _ollama_reachable() -> bool:
    import urllib.request
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        urllib.request.urlopen(f"{base_url}/api/tags", timeout=2)
        return True
    except Exception:
        return False


def run_smoke_check(provider: str, model: str | None = None) -> tuple[bool, str, str]:
    """
    Call get_llm() for a provider and invoke a minimal prompt.

    Returns:
        (success, status_label, detail)
    """
    try:
        llm = get_llm(provider, model=model)
        response = llm.invoke(SMOKE_PROMPT)
        return True, "[green]PASS[/green]", response.content.strip()
    except EnvironmentError as e:
        return False, "[yellow]SKIP[/yellow]", f"Missing key — {str(e).splitlines()[0]}"
    except Exception as e:
        return False, "[red]FAIL[/red]", str(e)[:80]


def show_environment_summary() -> None:
    """Print a summary of which providers are configured."""
    console.rule("[bold]agentic-patterns — Environment[/bold]")

    table = Table(show_lines=True)
    table.add_column("Provider",  style="bold", width=18)
    table.add_column("Default Model", width=28)
    table.add_column("Ready?", width=10)
    table.add_column("Detail", width=36)

    checks = {
        "ollama":    ("Ollama running",       _ollama_reachable()),
        "anthropic": ("ANTHROPIC_API_KEY set", bool(os.getenv("ANTHROPIC_API_KEY"))),
        "openai":    ("OPENAI_API_KEY set",    bool(os.getenv("OPENAI_API_KEY"))),
    }

    for provider, (label, ready) in checks.items():
        status = "[green]Yes[/green]" if ready else "[yellow]No[/yellow]"
        table.add_row(provider, DEFAULTS[provider], status, label)

    console.print(table)

    tracing = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"
    project = os.getenv("LANGCHAIN_PROJECT", "default")
    if tracing:
        console.print(f"\n[green]LangSmith tracing ON[/green] — project: [bold]{project}[/bold]")
        console.print("[dim]Visit https://smith.langchain.com to see traces.[/dim]")
    else:
        console.print("\n[yellow]LangSmith tracing OFF[/yellow] — set LANGCHAIN_TRACING_V2=true in .env to enable.")


def run_single_provider(provider: str, model: str | None) -> None:
    """Run a smoke check against a single provider and print the result."""
    console.rule(f"[bold]Smoke check — {provider}[/bold]")
    used_model = model or DEFAULTS.get(provider, "?")
    console.print(f"[dim]Model:[/dim] {used_model}   [dim]Prompt:[/dim] {SMOKE_PROMPT}\n")

    success, status, detail = run_smoke_check(provider, model)
    console.print(f"Status : {status}")
    console.print(f"Response: {detail}")

    if success:
        console.print(Panel(
            f"[green]get_llm('{provider}') is working.[/green]\n\n"
            f"Import it in any pattern file:\n"
            f"  [cyan]from agentic_patterns.core.llm import get_llm[/cyan]\n"
            f"  [cyan]llm = get_llm('{provider}')[/cyan]",
            border_style="green",
        ))
    sys.exit(0 if success else 1)


def run_all_providers() -> None:
    """Run smoke checks against all providers and print a summary table."""
    show_environment_summary()

    console.rule("\n[bold]Smoke checks[/bold]")
    console.print(f"[dim]Prompt:[/dim] {SMOKE_PROMPT}\n")

    table = Table(show_lines=True)
    table.add_column("Provider", style="bold", width=18)
    table.add_column("Model", width=28)
    table.add_column("Status", width=10)
    table.add_column("Response", width=36)

    for provider in VALID_PROVIDERS:
        success, status, detail = run_smoke_check(provider)
        table.add_row(provider, DEFAULTS[provider], status, detail)

    console.print(table)
    console.print(
        "\n[dim]Run unit tests:[/dim]  [cyan]pytest tests/ -m unit[/cyan]\n"
        "[dim]Run smoke tests:[/dim] [cyan]pytest tests/ -m smoke[/cyan]\n"
        "[dim]Run all tests:[/dim]   [cyan]pytest tests/[/cyan]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="agentic-patterns entry point — verify LLM setup and run smoke checks",
    )
    parser.add_argument(
        "--provider",
        choices=VALID_PROVIDERS,
        default=None,
        help="Test a specific provider only. Omit to test all providers.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override the default model for the chosen provider.",
    )
    args = parser.parse_args()

    if args.provider:
        run_single_provider(args.provider, args.model)
    else:
        run_all_providers()


if __name__ == "__main__":
    main()