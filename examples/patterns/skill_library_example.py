"""
examples/patterns/skill_library_example.py
============================================
Runnable example for Pattern 8: Skill Library Agent.

WHAT THIS EXAMPLE DOES
-----------------------
Builds a library of 10 tools across 4 categories (math, text, io, data),
then runs queries that should select different subsets, demonstrating that:

  1. A math query selects math tools (not text/io tools)
  2. A text query selects text tools
  3. An io query selects filesystem tools
  4. An unrelated query selects the fewest tools

Shows both selection strategies side by side:
  - LLM-based  (always available, no embedding model needed)
  - Semantic   (faster, requires OpenAI key for embeddings)

HOW TO RUN
----------
  # LLM selection (default, no embedding key needed)
  uv run python examples/patterns/skill_library_example.py

  # Semantic selection (requires OPENAI_API_KEY for embeddings)
  uv run python examples/patterns/skill_library_example.py --strategy semantic

  # Compare both strategies on the same queries
  uv run python examples/patterns/skill_library_example.py --compare

  # Interactive mode
  uv run python examples/patterns/skill_library_example.py --interactive

  # Different provider
  uv run python examples/patterns/skill_library_example.py --provider openai

PREREQUISITES
-------------
  - .env file with ANTHROPIC_API_KEY
  - OPENAI_API_KEY only needed for --strategy semantic
  - uv sync --group dev
"""

import argparse
import math
import os
import sys

from dotenv import load_dotenv
from langchain_core.tools import tool
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

load_dotenv(override=True)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.skill_library_agent import (
    Skill,
    SkillAgentResult,
    SkillLibrary,
    build_skill_agent,
    run_skill_agent,
)

console = Console()


# ---------------------------------------------------------------------------
# Define a rich skill library (10 tools across 4 categories)
# ---------------------------------------------------------------------------

@tool
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b

@tool
def subtract(a: float, b: float) -> float:
    """Subtract b from a."""
    return a - b

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

@tool
def square_root(n: float) -> float:
    """Calculate the square root of a number."""
    return math.sqrt(n)

@tool
def summarise_text(text: str) -> str:
    """Summarise a block of text into 3 key bullet points."""
    words = text.split()
    return f"• Contains {len(words)} words\n• Topic: {' '.join(words[:5])}...\n• (Summary placeholder)"

@tool
def count_words(text: str) -> int:
    """Count the number of words in a text string."""
    return len(text.split())

@tool
def to_uppercase(text: str) -> str:
    """Convert text to uppercase."""
    return text.upper()

@tool
def read_file(path: str) -> str:
    """Read the contents of a file. Returns file content as a string."""
    try:
        with open(path) as f:
            return f.read()
    except FileNotFoundError:
        return f"ERROR: File not found: {path}"
    except IsADirectoryError:
        return f"ERROR: '{path}' is a directory, not a file. Use list_directory to see its contents."
    except PermissionError:
        return f"ERROR: Permission denied reading: {path}"

@tool
def list_directory(path: str) -> str:
    """List all files in a directory."""
    import os as _os
    try:
        files = _os.listdir(path)
        return "\n".join(files) or "(empty directory)"
    except Exception as e:
        return f"ERROR: {e}"

@tool
def sort_list(items: str) -> str:
    """Sort a comma-separated list of items alphabetically."""
    return ", ".join(sorted(i.strip() for i in items.split(",")))


def build_demo_library(embeddings=None) -> SkillLibrary:
    """Build the demo skill library with 10 tools."""
    lib = SkillLibrary(embeddings=embeddings)
    lib.register_many([
        Skill(add,           category="math",  tags=["arithmetic", "sum", "plus"]),
        Skill(subtract,      category="math",  tags=["arithmetic", "minus", "difference"]),
        Skill(multiply,      category="math",  tags=["arithmetic", "product", "times"]),
        Skill(square_root,   category="math",  tags=["arithmetic", "sqrt", "root"]),
        Skill(summarise_text, category="text", tags=["nlp", "summary", "summarize"]),
        Skill(count_words,   category="text",  tags=["nlp", "word count", "length"]),
        Skill(to_uppercase,  category="text",  tags=["nlp", "format", "case"]),
        Skill(read_file,     category="io",    tags=["filesystem", "files", "read"]),
        Skill(list_directory, category="io",   tags=["filesystem", "directory", "ls"]),
        Skill(sort_list,     category="data",  tags=["sorting", "order", "alphabetical"]),
    ])
    if embeddings is not None:
        lib.build_index()
    return lib


# ---------------------------------------------------------------------------
# Demo queries — each expected to select a different category
# ---------------------------------------------------------------------------

DEMO_QUERIES = [
    ("Math",  "What is the square root of 144 plus 5 multiplied by 3?"),
    ("Text",  "Count the words in 'The quick brown fox jumps over the lazy dog' and convert it to uppercase."),
    ("IO",    "List the files in /tmp and read the first one you find."),
    ("Data",  "Sort this list alphabetically: banana, apple, cherry, date"),
]


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

CATEGORY_COLORS = {
    "math": "cyan", "text": "green", "io": "yellow", "data": "magenta",
}


def print_result(result: SkillAgentResult, query_label: str) -> None:
    console.print(f"\n[dim]Query ({query_label}):[/dim] {result.user_input[:80]}")
    console.print(
        f"[dim]Selected ({len(result.selected_tools)}/{result.total_skills}):[/dim] "
        + ", ".join(f"[cyan]{t}[/cyan]" for t in result.selected_tools)
    )
    if result.tools_used:
        console.print(
            f"[dim]Used:[/dim] " + ", ".join(f"[green]{t}[/green]" for t in result.tools_used)
        )
    console.print(Panel(result.response[:400], border_style="blue", padding=(0, 1)))


def print_comparison_table(
    results_llm: list[tuple[str, SkillAgentResult]],
    results_sem: list[tuple[str, SkillAgentResult]],
) -> None:
    table = Table(title="Selection Strategy Comparison", show_lines=True)
    table.add_column("Query",    width=20)
    table.add_column("LLM Selected",      width=28)
    table.add_column("Semantic Selected", width=28)
    table.add_column("Same?", width=8)

    for (label, r_llm), (_, r_sem) in zip(results_llm, results_sem):
        llm_names = set(r_llm.selected_tools)
        sem_names = set(r_sem.selected_tools)
        same = "[green]Yes[/green]" if llm_names == sem_names else "[yellow]No[/yellow]"
        table.add_row(
            label,
            ", ".join(r_llm.selected_tools[:3]),
            ", ".join(r_sem.selected_tools[:3]),
            same,
        )
    console.print(table)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_demo(provider: str, model: str | None, strategy: str) -> None:
    """Run batch demo with preset queries."""
    console.print(Panel(
        "[bold]Pattern 8: Skill Library Agent[/bold]\n"
        f"[dim]Strategy: {strategy} | "
        "Selects relevant tools from a library of 10 before each query.[/dim]",
        border_style="cyan",
    ))

    embeddings = None
    if strategy == "semantic":
        try:
            from langchain_openai import OpenAIEmbeddings
            embeddings = OpenAIEmbeddings()
            console.print("[dim]Using OpenAI embeddings for semantic search[/dim]")
        except Exception as e:
            console.print(f"[yellow]Cannot load OpenAI embeddings ({e}). Falling back to LLM.[/yellow]")
            strategy = "llm"

    llm     = get_llm(provider, model=model)
    lib     = build_demo_library(embeddings)
    console.print(f"\n{lib.describe()}\n")

    graph = build_skill_agent(llm, lib, top_k=4, strategy=strategy)

    for label, query in DEMO_QUERIES:
        console.print(Rule(f"[bold]{label} Query[/bold]"))
        result = run_skill_agent(graph, lib, query, thread_id=f"demo-{label.lower()}")
        print_result(result, label)


def run_compare(provider: str, model: str | None) -> None:
    """Compare LLM vs semantic selection on the same queries."""
    console.print(Panel(
        "[bold]Pattern 8: Strategy Comparison[/bold]\n"
        "[dim]LLM selection vs semantic selection on identical queries.[/dim]",
        border_style="cyan",
    ))

    llm = get_llm(provider, model=model)

    # LLM selection
    lib_llm = build_demo_library()
    graph_llm = build_skill_agent(llm, lib_llm, top_k=3, strategy="llm")
    results_llm = []
    for label, query in DEMO_QUERIES:
        r = run_skill_agent(graph_llm, lib_llm, query, thread_id=f"cmp-llm-{label}")
        results_llm.append((label, r))

    # Semantic selection
    try:
        from langchain_openai import OpenAIEmbeddings
        emb = OpenAIEmbeddings()
        lib_sem = build_demo_library(embeddings=emb)
        graph_sem = build_skill_agent(llm, lib_sem, top_k=3, strategy="semantic")
        results_sem = []
        for label, query in DEMO_QUERIES:
            r = run_skill_agent(graph_sem, lib_sem, query, thread_id=f"cmp-sem-{label}")
            results_sem.append((label, r))
        print_comparison_table(results_llm, results_sem)
    except Exception as e:
        console.print(f"[yellow]Semantic comparison skipped: {e}[/yellow]")
        console.print("[dim]LLM selection results only:[/dim]")
        for label, result in results_llm:
            print_result(result, label)


def run_interactive(provider: str, model: str | None, strategy: str) -> None:
    """Interactive mode."""
    llm = get_llm(provider, model=model)
    lib = build_demo_library()
    graph = build_skill_agent(llm, lib, top_k=4, strategy=strategy)

    console.print(Panel(
        "[bold]Pattern 8: Skill Library (Interactive)[/bold]\n"
        "[dim]Ask anything. The agent selects the relevant tools first.[/dim]",
        border_style="cyan",
    ))
    console.print(f"\n{lib.describe()}\n")
    console.print("[dim]Type 'library' to see all skills. Type 'quit' to exit.[/dim]\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if user_input.lower() in ("library", "skills", "tools"):
            console.print(lib.describe())
            continue
        if not user_input:
            continue

        result = run_skill_agent(graph, lib, user_input, thread_id="interactive")
        print_result(result, "custom")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Skill Library Agent — runnable example")
    parser.add_argument("--provider",    choices=["ollama", "anthropic", "openai"], default="ollama")
    parser.add_argument("--model",       default="laguna-xs-2.1:nvfp4")
    parser.add_argument("--strategy",    choices=["auto", "llm", "semantic"], default="llm")
    parser.add_argument("--compare",     action="store_true", help="Compare LLM vs semantic selection")
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    if args.compare:
        run_compare(args.provider, args.model)
    elif args.interactive:
        run_interactive(args.provider, args.model, args.strategy)
    else:
        run_demo(args.provider, args.model, args.strategy)

    console.print(Rule("[bold green]Example complete[/bold green]"))
    console.print(
        "\n[dim]Next steps:[/dim]\n"
        "  - Add more tools to build_demo_library()\n"
        "  - Try --strategy semantic with OpenAI embeddings\n"
        "  - Try --compare to see both strategies side by side\n"
        "  - See docs/08-skill-library-agent.md for full documentation\n"
    )


if __name__ == "__main__":
    main()