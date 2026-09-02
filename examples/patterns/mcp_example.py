"""
examples/patterns/mcp_example.py
==================================
Runnable example for Pattern 7: MCP Agent.

WHAT THIS EXAMPLE DOES
-----------------------
Connects to a local filesystem MCP server, discovers its tools,
then answers questions about files in a temp directory.

Also demonstrates the out-of-scope response when asked about
something the connected servers cannot handle (e.g. sending email).

HOW TO RUN
----------
  # Requires uvx (install with: pip install uv)
  uv run python examples/patterns/mcp_example.py

  # With Anthropic (default)
  uv run python examples/patterns/mcp_example.py --provider anthropic

  # With OpenAI
  uv run python examples/patterns/mcp_example.py --provider openai

  # Point at your own directory
  uv run python examples/patterns/mcp_example.py --dir /path/to/your/dir

  # Interactive mode
  uv run python examples/patterns/mcp_example.py --interactive

  # Remote SSE server (replace with your own URL)
  uv run python examples/patterns/mcp_example.py --remote http://localhost:8000/sse

PREREQUISITES
-------------
  - .env file with ANTHROPIC_API_KEY (or Ollama running locally)
  - uv installed: pip install uv
  - uv sync --group dev
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

load_dotenv(override=True)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from agentic_patterns.core.llm import get_llm
from agentic_patterns.patterns.mcp_agent import (
    McpAgentBundle,
    McpAgentResult,
    McpServerConfig,
    build_mcp_agent,
    run_mcp_agent,
)

console = Console()


# ---------------------------------------------------------------------------
# Demo file setup
# ---------------------------------------------------------------------------

def setup_demo_files(directory: Path) -> None:
    """Create a small set of demo files for the filesystem server."""
    (directory / "readme.txt").write_text(
        "This is the agentic-patterns demo directory.\n"
        "It contains sample files for the MCP filesystem example.\n"
        "Created by mcp_example.py."
    )
    (directory / "notes.txt").write_text(
        "Meeting notes - 2025-05-01\n"
        "Attendees: JT, Alice, Bob\n"
        "Topics: LangGraph patterns, MCP integration, testing strategy\n"
        "Action items:\n"
        "  - JT: Implement MCP agent pattern\n"
        "  - Alice: Review documentation\n"
        "  - Bob: Set up CI pipeline"
    )
    (directory / "data.csv").write_text(
        "name,score,status\n"
        "react_agent,95,done\n"
        "reflection_agent,88,done\n"
        "plan_execute_agent,91,done\n"
        "multi_agent,87,done\n"
        "hitl_agent,93,done\n"
        "router_agent,96,done\n"
        "mcp_agent,0,in_progress\n"
    )
    console.print(f"[dim]Demo files created in {directory}[/dim]")


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def print_tools(bundle: McpAgentBundle) -> None:
    """Print a table of all discovered MCP tools."""
    if not bundle.tool_infos:
        console.print("[yellow]No tools discovered.[/yellow]")
        return

    table = Table(title=f"Discovered MCP Tools ({len(bundle.tool_infos)})", show_lines=True)
    table.add_column("Tool",        width=28)
    table.add_column("Server",      width=16)
    table.add_column("Description", width=52)

    for tool in bundle.tool_infos:
        desc = tool.description[:80] + "..." if len(tool.description) > 80 else tool.description
        table.add_row(tool.name, tool.server, desc)

    console.print(table)


def print_result(result: McpAgentResult) -> None:
    """Print a formatted result."""
    if result.out_of_scope:
        console.print(Panel(
            result.response,
            title="[yellow]Out of Scope[/yellow]",
            border_style="yellow",
        ))
    else:
        tools_note = (
            f"\n\n[dim]Tools used: {', '.join(result.tools_used)}[/dim]"
            if result.tools_used else ""
        )
        console.print(Panel(
            result.response + tools_note,
            title="[green]Response[/green]",
            border_style="green",
        ))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_demo(
    provider: str,
    model: str | None,
    directory: Path,
    remote_url: str | None,
) -> None:
    """Run the batch demo with preset questions."""

    # Build server config
    if remote_url:
        server_configs: dict[str, McpServerConfig] = {
            "remote": {"url": remote_url, "transport": "sse"},
        }
        console.print(f"[dim]Connecting to remote MCP server: {remote_url}[/dim]")
    else:
        setup_demo_files(directory)
        server_configs = {
            "filesystem": {
                "command": "npx",
                "args":    ["-y", "@modelcontextprotocol/server-filesystem", str(directory)],
                "transport": "stdio",
            }
        }
        console.print(f"[dim]Launching filesystem MCP server on: {directory}[/dim]")

    console.print(Panel(
        "[bold]Pattern 7: MCP Agent[/bold]\n"
        "[dim]Discovers tools from MCP servers at runtime, uses them to answer "
        "questions, and explains what's out of scope.[/dim]",
        border_style="cyan",
    ))

    # Build the agent
    console.print("\n[dim]Connecting to MCP servers and discovering tools...[/dim]")
    llm    = get_llm(provider, model=model)
    bundle = build_mcp_agent(llm, server_configs=server_configs)

    # Show discovered tools
    console.print()
    print_tools(bundle)

    # Demo questions
    questions = [
        ("In-scope",  "List all files in the directory and summarise what each one contains."),
        ("In-scope",  "Read notes.txt and give me the action items assigned to JT."),
        ("In-scope",  "Read data.csv and tell me which patterns are done and what the average score is."),
        ("Out-scope", "Send an email to jt@example.com with the contents of readme.txt."),
        ("Out-scope", "Search the web for the latest LangGraph release notes."),
    ]

    for label, question in questions:
        color = "green" if label == "In-scope" else "yellow"
        console.print(Rule(f"[{color}]{label}[/{color}]"))
        console.print(f"[dim]Q:[/dim] {question}\n")

        result = run_mcp_agent(
            bundle, question, thread_id=f"demo-{label.lower().replace('-', '')}"
        )
        print_result(result)


def run_interactive(
    provider: str,
    model: str | None,
    directory: Path,
    remote_url: str | None,
) -> None:
    """Interactive mode — type your own questions."""

    if remote_url:
        server_configs: dict[str, McpServerConfig] = {
            "remote": {"url": remote_url, "transport": "sse"},
        }
    else:
        setup_demo_files(directory)
        server_configs = {
            "filesystem": {
                "command": "npx",
                "args":    ["-y", "@modelcontextprotocol/server-filesystem", str(directory)],
                "transport": "stdio",
            }
        }

    console.print(Panel(
        "[bold]Pattern 7: MCP Agent (Interactive)[/bold]\n"
        "[dim]Ask anything — the agent will use available MCP tools or tell you "
        "what server you'd need to add.[/dim]",
        border_style="cyan",
    ))

    llm    = get_llm(provider, model=model)
    bundle = build_mcp_agent(llm, server_configs=server_configs)

    print_tools(bundle)
    console.print("\n[dim]Type 'tools' to list available tools. Type 'quit' to exit.[/dim]\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if user_input.lower() == "tools":
            print_tools(bundle)
            continue
        if not user_input:
            continue

        result = run_mcp_agent(bundle, user_input, thread_id="interactive")
        print_result(result)
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="MCP Agent — runnable example")
    parser.add_argument("--provider",     choices=["ollama", "anthropic", "openai"], default="ollama")
    parser.add_argument("--model",        default="qwen3.8:27b-mlx")
    parser.add_argument("--dir",          default=None, help="Directory for filesystem server (default: tmp)")
    parser.add_argument("--remote",       default=None, help="Remote MCP server URL (SSE)")
    parser.add_argument("--interactive",  action="store_true")
    args = parser.parse_args()

    # Set up directory
    if args.dir:
        directory = Path(args.dir)
        directory.mkdir(parents=True, exist_ok=True)
        run_dir = directory
        cleanup = False
    else:
        tmp = tempfile.mkdtemp(prefix="mcp_demo_")
        run_dir = Path(tmp)
        cleanup = True

    try:
        if args.interactive:
            run_interactive(args.provider, args.model, run_dir, args.remote)
        else:
            run_demo(args.provider, args.model, run_dir, args.remote)
    finally:
        if cleanup:
            import shutil
            shutil.rmtree(run_dir, ignore_errors=True)

    console.print(Rule("[bold green]Example complete[/bold green]"))
    console.print(
        "\n[dim]Next steps:[/dim]\n"
        "  - Add more MCP servers to server_configs\n"
        "  - Try a remote server with --remote http://your-server/sse\n"
        "  - See docs/07-mcp-agent.md for full documentation\n"
    )


if __name__ == "__main__":
    main()