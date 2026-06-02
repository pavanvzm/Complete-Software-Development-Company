"""Planner Agent — analyses the user prompt and produces an execution plan.

This node reads the workspace structure and delegates to the LLM to
produce a ``PlannerOutput`` (list of ordered steps).
"""

from __future__ import annotations

from pathlib import Path

from src.agents.llm import llm_structured
from src.models.sops import PLANNER_SYSTEM_PROMPT, planner_prompt
from src.models.state import OpenBuffState, PlannerOutput


def _build_file_listing(workspace_path: str, max_depth: int = 3) -> str:
    """Walk the workspace and return a compact text listing of files.

    Skips common noisy directories (node_modules, .git, __pycache__, etc.).
    """
    ignore = {
        ".git",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "dist",
        "build",
        ".tox",
        "egg-info",
    }

    ws = Path(workspace_path).resolve()
    lines: list[str] = []

    def _walk(current: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = sorted(current.iterdir(), key=lambda p: (p.is_file(), p.name))
        except PermissionError:
            return
        for entry in entries:
            if entry.name in ignore or entry.name.startswith("."):
                continue
            rel = entry.relative_to(ws)
            if entry.is_dir():
                lines.append(f"{rel}/")
                _walk(entry, depth + 1)
            else:
                lines.append(str(rel))

    _walk(ws, 0)
    return "\n".join(lines) if lines else "(empty workspace)"


def planner_node(state: OpenBuffState) -> dict:
    """LangGraph node: produce an ordered execution plan.

    Returns a partial state dict with ``execution_plan``, ``messages``,
    and any assumptions the planner made.
    """
    file_listing = _build_file_listing(state.workspace_path)
    user_msg = (
        f"User request: {state.user_prompt}\n\n"
        f"{planner_prompt(state.workspace_path, file_listing)}"
    )

    output: PlannerOutput = llm_structured(
        system_prompt=PLANNER_SYSTEM_PROMPT,
        user_prompt=user_msg,
        response_format=PlannerOutput,
    )

    plan_summary = (
        f"Planner produced {len(output.steps)} step(s)."
        + (
            f"  Assumptions: {'; '.join(output.assumptions)}"
            if output.assumptions
            else ""
        )
    )

    return {
        "execution_plan": output.steps,
        "current_step_index": 0,
        "messages": [plan_summary],
    }
