"""OpenBuff — Terminal-based AI coding assistant.

Run this file directly to launch the interactive CLI:

    python main.py

Or specify a workspace and prompt via arguments:

    python main.py --workspace /path/to/project --prompt "Add type hints to utils.py"
"""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from src.graph.builder import compile_graph

console = Console()


def _banner() -> None:
    """Print a stylish welcome banner."""
    banner = Text()
    banner.append("⚔️  ", style="bold yellow")
    banner.append("OpenBuff", style="bold cyan")
    banner.append(" — AI Coding Assistant", style="dim")
    console.print(Panel(banner, border_style="cyan", padding=(0, 1)))


def _stream_messages(messages: list[str]) -> None:
    """Print each agent message as it arrives, with colour-coded prefixes."""
    icons = {
        "Planner": "📋",
        "Coder": "✏️ ",
        "Executor": "⚡",
        "Reviewer": "🔍",
    }
    for msg in messages:
        prefix = msg.split(":")[0] if ":" in msg else ""
        icon = icons.get(prefix, "🤖")
        style = {
            "Planner": "bold blue",
            "Coder": "bold green",
            "Executor": "bold yellow",
            "Reviewer": "bold magenta",
        }.get(prefix, "white")
        console.print(f"  {icon} [{style}]{msg}[/]")


def _print_summary(summary: str, success: bool) -> None:
    """Print the final summary in a styled panel."""
    if success:
        console.print()
        console.print(
            Panel(
                f"[bold green]✅ Done![/]\n\n{summary}",
                title="Result",
                border_style="green",
                padding=(1, 2),
            )
        )
    else:
        console.print()
        console.print(
            Panel(
                f"[bold red]❌ Failed[/]\n\n{summary}",
                title="Result",
                border_style="red",
                padding=(1, 2),
            )
        )


def _print_plan_table(plan: list) -> None:
    """Print the execution plan as a table."""
    table = Table(title="Execution Plan", border_style="cyan", show_lines=True)
    table.add_column("#", style="dim", width=3)
    table.add_column("Action", style="bold")
    table.add_column("File", style="green")
    table.add_column("Description")
    for step in plan:
        table.add_row(
            str(step.step_id),
            step.action,
            step.file_path,
            step.description,
        )
    console.print(table)


def run_interactive(workspace: str | None = None, prompt: str | None = None) -> None:
    """Run the interactive CLI loop."""
    _banner()

    # --- Gather inputs ---------------------------------------------------
    if workspace is None:
        workspace = Prompt.ask(
            "📂 Workspace path",
            default=".",
        )
    if prompt is None:
        prompt = Prompt.ask("💬 What should I build?")

    console.print()
    console.print(f"  [dim]Workspace:[/] {workspace}")
    console.print(f"  [dim]Request:[/]   {prompt}")
    console.print()

    # --- Compile and invoke the graph ------------------------------------
    graph = compile_graph()
    initial_state = {
        "user_prompt": prompt,
        "workspace_path": workspace,
    }

    # We use .invoke() which runs the graph to completion.
    # To stream messages, we could use .stream() but for Phase 5 we
    # keep it simple and print all messages at the end.
    with console.status(
        "[bold cyan]🤖 Agents are working…[/]", spinner="dots"
    ):
        try:
            result = graph.invoke(initial_state)
        except Exception as exc:
            console.print(f"\n  [bold red]Error:[/] {exc}")
            sys.exit(1)

    # --- Display results -------------------------------------------------
    messages = result.get("messages", [])
    if messages:
        console.print("\n[bold]Agent Thoughts:[/]")
        _stream_messages(messages)

    # Show the plan if available
    plan = result.get("execution_plan", [])
    if plan:
        console.print()
        _print_plan_table(plan)

    summary = result.get("summary", "No summary available.")
    success = result.get("success", False)
    _print_summary(summary, success)


def main() -> None:
    """CLI entry point with optional arguments."""
    parser = argparse.ArgumentParser(
        description="OpenBuff — Terminal-based AI coding assistant",
    )
    parser.add_argument(
        "--workspace", "-w",
        default=None,
        help="Path to the workspace root (default: current directory)",
    )
    parser.add_argument(
        "--prompt", "-p",
        default=None,
        help="Natural-language instruction (will be prompted interactively if omitted)",
    )
    args = parser.parse_args()
    run_interactive(workspace=args.workspace, prompt=args.prompt)


if __name__ == "__main__":
    main()
