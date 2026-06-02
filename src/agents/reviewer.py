"""Reviewer / QA Agent — validates code changes produced by the Coder.

Runs linters and syntax checks on modified files, then produces a
``ReviewerOutput`` via structured LLM output.  Returns a ``Command``
to handle retry routing with proper state reset.
"""

from __future__ import annotations

import json

from langgraph.graph import END
from langgraph.types import Command

from src.agents.llm import llm_structured
from src.constants import MAX_RETRIES
from src.models.sops import REVIEWER_SYSTEM_PROMPT, reviewer_prompt
from src.models.state import OpenBuffState, ReviewerOutput, ValidationResult

from src.tools.validation_tools import run_linter_or_test


def reviewer_node(state: OpenBuffState) -> Command:
    """LangGraph node: validate all file changes from the Coder.

    Returns a ``Command`` object that either routes to END (on success
    or exhausted retries) or back to the Coder with reset state for retry.
    """
    # --- Step 1: gather all files that need validation -------------------
    files_to_check: set[str] = set()

    # Full file writes
    for fp in state.file_changes:
        files_to_check.add(fp)

    # str_replace targets
    for change in state.str_replacements:
        files_to_check.add(change.file_path)

    # --- Step 2: run tool-level validation -------------------------------
    tool_results: list[ValidationResult] = []
    for fp in sorted(files_to_check):
        vr = run_linter_or_test(fp, state.workspace_path)
        tool_results.append(vr)

    # --- Step 3: LLM-assisted review ------------------------------------
    changes_summary = json.dumps(
        {
            "files_checked": sorted(files_to_check),
            "tool_results": [r.model_dump() for r in tool_results],
            "retry_count": state.retry_count,
        },
        indent=2,
    )

    user_msg = reviewer_prompt(
        changes_summary,
        state.validation_errors if state.validation_errors else None,
    )

    output: ReviewerOutput = llm_structured(
        system_prompt=REVIEWER_SYSTEM_PROMPT,
        user_prompt=user_msg,
        response_format=ReviewerOutput,
    )

    # Merge tool-level results with LLM results
    all_results = tool_results + output.results
    # Deduplicate by file_path (prefer the one that failed)
    seen: dict[str, ValidationResult] = {}
    for r in all_results:
        existing = seen.get(r.file_path)
        if existing is None or (not r.passed and existing.passed):
            seen[r.file_path] = r
    deduped = list(seen.values())

    all_passed = all(r.passed for r in deduped) and output.passed

    # --- Step 4: Build summary and route via Command ---------------------
    if all_passed:
        # Generate a human-readable summary of changes
        changed_files = sorted(set(list(state.file_changes.keys())
                                  + [c.file_path for c in state.str_replacements]))
        summary_lines = [f"Modified {len(changed_files)} file(s):"]
        for fp in changed_files:
            summary_lines.append(f"  - {fp}")
        summary = "\n".join(summary_lines)

        return Command(
            goto=END,
            update={
                "validation_results": deduped,
                "success": True,
                "summary": summary,
                "messages": ["Reviewer: ✅ All checks passed"],
            },
        )

    # Failed — decide whether to retry or give up
    error_summary = output.error_summary or "; ".join(
        r.error_output for r in deduped if not r.passed
    )
    fix = output.suggested_fix or "Review the errors and regenerate the code."
    error_msg = f"{error_summary} → Fix: {fix}"

    if state.retry_count >= MAX_RETRIES:
        # Exhausted retries — finish with failure
        return Command(
            goto=END,
            update={
                "validation_results": deduped,
                "success": False,
                "retry_count": state.retry_count + 1,
                "summary": f"Failed after {MAX_RETRIES} retry(ies): {error_msg}",
                "messages": [
                    f"Reviewer: ❌ Failed after {MAX_RETRIES} retries — giving up"
                ],
            },
        )

    # Retry — reset step index and clear stale changes so the Coder
    # re-processes all steps with error context from scratch.
    return Command(
        goto="coder",
        update={
            "validation_results": deduped,
            "validation_errors": [error_msg],
            "retry_count": state.retry_count + 1,
            "current_step_index": 0,
            "file_changes": {},
            "str_replacements": [],
            "messages": [
                f"Reviewer: ❌ Validation failed — retry #{state.retry_count + 1}"
            ],
        },
    )
