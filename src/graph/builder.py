"""LangGraph orchestration for OpenBuff.

Builds and compiles the multi-agent ``StateGraph``:

    START → Planner → Coder ↻ (loop per step) → Executor → Reviewer
                                                             ↓
                                               ┌─── pass ──→ END
                                               └── fail ──→ Coder (retry, max 3)
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.agents.coder import coder_node
from src.agents.planner import planner_node
from src.agents.reviewer import reviewer_node
from src.constants import MAX_RETRIES
from src.models.state import OpenBuffState
from src.tools.file_tools import str_replace_file, write_file


# ---------------------------------------------------------------------------
# Executor node — applies pending file changes to disk
# ---------------------------------------------------------------------------

def executor_node(state: OpenBuffState) -> dict:
    """Apply all ``file_changes`` and ``str_replacements`` to disk.

    This runs between the Coder and the Reviewer so that the linter
    and syntax-checker can inspect the actual files on disk.
    """
    ws = state.workspace_path
    applied: list[str] = []

    # Full file writes
    for fp, content in state.file_changes.items():
        write_file(fp, content, ws)
        applied.append(fp)

    # str_replace operations
    for change in state.str_replacements:
        ok = str_replace_file(
            change.file_path,
            change.old_str or "",
            change.new_str or "",
            ws,
        )
        tag = change.file_path if ok else f"{change.file_path} (skipped — old_str not found)"
        applied.append(tag)

    return {
        "messages": [
            f"Executor: applied {len(applied)} change(s): {', '.join(applied)}"
        ],
    }


# ---------------------------------------------------------------------------
# Routing functions (conditional edges)
# ---------------------------------------------------------------------------

def _route_after_coder(state: OpenBuffState) -> str:
    """If there are more steps, loop back to the Coder.
    Otherwise proceed to the Executor → Reviewer pipeline.
    """
    if state.current_step_index < len(state.execution_plan):
        return "coder"
    return "executor"


def _route_after_reviewer(state: OpenBuffState) -> str | None:
    """This is a fallback; the reviewer_node itself returns ``Command``
    objects so this edge is rarely evaluated.  Kept for safety.
    """
    if state.success or state.retry_count >= MAX_RETRIES:
        return END
    return "coder"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """Construct the OpenBuff ``StateGraph`` (not yet compiled)."""
    builder = StateGraph(OpenBuffState)

    # --- Add nodes -------------------------------------------------------
    builder.add_node("planner", planner_node)
    builder.add_node("coder", coder_node)
    builder.add_node("executor", executor_node)
    builder.add_node("reviewer", reviewer_node)

    # --- Wire edges ------------------------------------------------------
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "coder")

    # Coder → (more steps?) → Coder  |  (done) → Executor
    builder.add_conditional_edges(
        "coder",
        _route_after_coder,
        {"coder": "coder", "executor": "executor"},
    )

    # Executor → Reviewer (always)
    builder.add_edge("executor", "reviewer")

    # Reviewer → (pass / retries exhausted) → END  |  (fail) → Coder (retry)
    # NOTE: The reviewer_node returns Command objects for retry, so this
    # conditional edge is a fallback for the happy path only.
    builder.add_conditional_edges(
        "reviewer",
        _route_after_reviewer,
        {END: END, "coder": "coder"},
    )

    return builder


def compile_graph(checkpointer: MemorySaver | None = None) -> StateGraph:
    """Build, compile, and return the OpenBuff graph.

    Parameters
    ----------
    checkpointer:
        Optional ``MemorySaver`` for state persistence.  Created
        automatically if not provided.
    """
    builder = build_graph()
    cp = checkpointer or MemorySaver()
    return builder.compile(checkpointer=cp)
