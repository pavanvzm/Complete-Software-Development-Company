"""State definitions for the OpenBuff LangGraph orchestration."""

from __future__ import annotations

import operator
from typing import Annotated, Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Sub-models used inside the graph state
# ---------------------------------------------------------------------------

class ExecutionStep(BaseModel):
    """A single step produced by the Planner Agent."""

    step_id: int = Field(description="Zero-based index of this step.")
    action: Literal["read", "create", "modify", "delete"] = Field(
        description="The file-level action to perform."
    )
    file_path: str = Field(description="Relative path to the target file.")
    description: str = Field(
        description="Human-readable rationale for *why* this step is needed."
    )
    details: str = Field(
        default="",
        description=(
            "Optional extra context (e.g. which function to edit, what the "
            "new file should contain at a high level)."
        ),
    )


class FileChange(BaseModel):
    """Represents a concrete file mutation produced by the Coder Agent."""

    file_path: str = Field(description="Relative path to the target file.")
    action: Literal["create", "write", "str_replace"] = Field(
        description="How the file should be modified."
    )
    content: str | None = Field(
        default=None,
        description="Full file content (for create/write).",
    )
    old_str: str | None = Field(
        default=None,
        description="The exact string to replace (for str_replace).",
    )
    new_str: str | None = Field(
        default=None,
        description="The replacement string (for str_replace).",
    )


class ValidationResult(BaseModel):
    """Outcome of a single validation check."""

    file_path: str
    passed: bool
    error_output: str = ""


# ---------------------------------------------------------------------------
# Main graph state
# ---------------------------------------------------------------------------

class OpenBuffState(BaseModel):
    """Pydantic model used as the schema for the LangGraph ``StateGraph``.

    Every node reads from / writes to an instance of this model.
    Fields annotated with ``operator.add`` accumulate across node returns
    instead of being overwritten.
    """

    # --- Input -----------------------------------------------------------
    user_prompt: str = Field(description="The natural-language instruction from the user.")
    workspace_path: str = Field(
        default=".",
        description="Absolute or relative path to the project root.",
    )

    # --- Planner output --------------------------------------------------
    current_step_index: int = Field(
        default=0,
        description="Index of the step currently being executed by the Coder.",
    )
    execution_plan: list[ExecutionStep] = Field(
        default_factory=list,
        description="Ordered list of steps the Coder should execute.",
    )

    # --- Coder output ----------------------------------------------------
    file_changes: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Mapping of relative file path -> full new content. "
            "Populated after the Coder successfully generates code."
        ),
    )
    str_replacements: list[FileChange] = Field(
        default_factory=list,
        description="Granular str_replace operations when full-rewrite isn't needed.",
    )

    # --- Reviewer output -------------------------------------------------
    validation_results: list[ValidationResult] = Field(
        default_factory=list,
        description="Validation outcomes produced by the Reviewer.",
    )
    validation_errors: Annotated[list[str], operator.add] = Field(
        default_factory=list,
        description=(
            "Accumulated error logs from failed validations. "
            "Using ``operator.add`` so each retry appends rather than overwrites."
        ),
    )
    retry_count: int = Field(
        default=0,
        description="Number of times the Coder has been retried.",
    )

    # --- Agent communication ---------------------------------------------
    messages: Annotated[list[str], operator.add] = Field(
        default_factory=list,
        description="Running log of agent actions / thoughts for the CLI stream.",
    )

    # --- Final output ----------------------------------------------------
    summary: str = Field(
        default="",
        description="Final human-readable summary of all changes made.",
    )
    success: bool = Field(
        default=False,
        description="Whether the entire pipeline completed successfully.",
    )


# ---------------------------------------------------------------------------
# Structured-output schemas (used as response_format by litellm)
# These live at module level so agents can import them directly.
# ---------------------------------------------------------------------------

class PlannerOutput(BaseModel):
    """Structured output schema for the Planner Agent."""

    steps: list[ExecutionStep] = Field(description="Ordered execution plan.")
    assumptions: list[str] = Field(
        default_factory=list,
        description="Any assumptions made due to ambiguous instructions.",
    )


class CoderOutput(BaseModel):
    """Structured output schema for the Coder Agent."""

    file_path: str = Field(description="Relative path to the target file.")
    action: Literal["create", "write", "str_replace"] = Field(
        description="How the file should be modified."
    )
    content: str | None = Field(
        default=None,
        description="Full file content (for create/write).",
    )
    old_str: str | None = Field(
        default=None,
        description="Exact string to replace (for str_replace).",
    )
    new_str: str | None = Field(
        default=None,
        description="Replacement string (for str_replace).",
    )
    needs_more_context: bool = Field(
        default=False,
        description="Set true if you need to read the file first.",
    )
    notes: str = Field(
        default="",
        description="Explanation when needs_more_context is true.",
    )


class ReviewerOutput(BaseModel):
    """Structured output schema for the Reviewer Agent."""

    passed: bool = Field(description="True only when all checks succeed.")
    results: list[ValidationResult] = Field(
        default_factory=list,
        description="Per-file validation outcomes.",
    )
    error_summary: str = Field(
        default="",
        description="Concise human-readable error log (empty when passed).",
    )
    suggested_fix: str = Field(
        default="",
        description="How the Coder should fix failures (empty when passed).",
    )
