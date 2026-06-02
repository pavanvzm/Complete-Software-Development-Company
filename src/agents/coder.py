"""Coder Agent — generates file content or str_replace operations.

Receives a single execution step from the plan, reads the target file
when needed, and produces a ``CoderOutput`` via structured LLM output.
"""

from __future__ import annotations

from src.agents.llm import llm_structured
from src.models.sops import CODER_SYSTEM_PROMPT, coder_prompt
from src.models.state import CoderOutput, OpenBuffState
from src.tools.file_tools import read_file as _read_file


def coder_node(state: OpenBuffState) -> dict:
    """LangGraph node: generate code for the current execution step.

    Reads the current step from ``execution_plan[current_step_index]``,
    optionally reads the target file, then calls the LLM to produce a
    ``CoderOutput``.

    Returns a partial state dict with ``file_changes`` and/or
    ``str_replacements`` updates, plus an incremented ``current_step_index``
    and status messages.
    """
    idx = state.current_step_index
    steps = state.execution_plan

    if idx >= len(steps):
        return {"messages": ["Coder: no more steps to execute."]}

    step = steps[idx]
    step_json = step.model_dump_json()

    # Attempt to read the target file if it exists
    file_content: str | None = None
    try:
        file_content = _read_file(step.file_path, state.workspace_path)
    except (FileNotFoundError, ValueError):
        file_content = None

    # If we have prior validation errors, append them as context
    extra_context = ""
    if state.validation_errors:
        extra_context = (
            "\n\n**Previous errors (please fix these):**\n"
            + "\n".join(state.validation_errors[-3:])  # last 3 errors
        )

    user_msg = coder_prompt(step_json, file_content) + extra_context

    output: CoderOutput = llm_structured(
        system_prompt=CODER_SYSTEM_PROMPT,
        user_prompt=user_msg,
        response_format=CoderOutput,
    )

    # If the LLM says it needs more context, don't advance — the graph
    # will route appropriately.
    if output.needs_more_context:
        return {
            "messages": [
                f"Coder needs more context for step {idx}: {output.notes}"
            ],
        }

    # Build state updates based on the action type
    updates: dict = {}
    new_file_changes = dict(state.file_changes)
    new_str_replacements = list(state.str_replacements)

    if output.action in ("create", "write") and output.content is not None:
        new_file_changes[output.file_path] = output.content
        updates["file_changes"] = new_file_changes
    elif output.action == "str_replace" and output.old_str and output.new_str:
        from src.models.state import FileChange

        new_str_replacements.append(
            FileChange(
                file_path=output.file_path,
                action="str_replace",
                old_str=output.old_str,
                new_str=output.new_str,
            )
        )
        updates["str_replacements"] = new_str_replacements

    updates["current_step_index"] = idx + 1
    updates["messages"] = [
        f"Coder: step {idx} — {output.action} `{output.file_path}`"
    ]

    return updates
