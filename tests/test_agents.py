"""Tests for agent nodes — planner, coder, reviewer (with mocked LLM)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from pathlib import Path

from src.agents.planner import planner_node, _build_file_listing
from src.agents.coder import coder_node
from src.agents.reviewer import reviewer_node
from src.models.state import (
    OpenBuffState,
    ExecutionStep,
    FileChange,
    ValidationResult,
    PlannerOutput,
    CoderOutput,
    ReviewerOutput,
)
from src.constants import MAX_RETRIES


# ---------------------------------------------------------------------------
# Helper: build a default state
# ---------------------------------------------------------------------------

def _make_state(**overrides) -> OpenBuffState:
    """Return a minimal valid OpenBuffState with overrides."""
    defaults = {
        "user_prompt": "test prompt",
        "workspace_path": ".",
    }
    defaults.update(overrides)
    return OpenBuffState(**defaults)


# ---------------------------------------------------------------------------
# _build_file_listing
# ---------------------------------------------------------------------------

class TestBuildFileListing:
    def test_lists_files(self, tmp_workspace: Path) -> None:
        listing = _build_file_listing(str(tmp_workspace))
        assert "src/" in listing
        assert "main.py" in listing
        assert "app.js" in listing

    def test_empty_workspace(self, tmp_path: Path) -> None:
        listing = _build_file_listing(str(tmp_path))
        assert listing == "(empty workspace)"

    def test_ignores_git(self, tmp_workspace: Path) -> None:
        git_dir = tmp_workspace / ".git"
        git_dir.mkdir()
        (git_dir / "config").write_text("x", encoding="utf-8")
        listing = _build_file_listing(str(tmp_workspace))
        assert ".git" not in listing


# ---------------------------------------------------------------------------
# planner_node
# ---------------------------------------------------------------------------

class TestPlannerNode:
    @patch("src.agents.planner.llm_structured")
    def test_returns_plan(self, mock_llm: MagicMock) -> None:
        mock_llm.return_value = PlannerOutput(
            steps=[
                ExecutionStep(
                    step_id=0,
                    action="read",
                    file_path="src/main.py",
                    description="Read main",
                ),
            ],
            assumptions=["Assuming default structure"],
        )
        state = _make_state(workspace_path=".")
        result = planner_node(state)

        assert len(result["execution_plan"]) == 1
        assert result["execution_plan"][0].file_path == "src/main.py"
        assert result["current_step_index"] == 0
        assert len(result["messages"]) == 1
        assert "1 step" in result["messages"][0]
        mock_llm.assert_called_once()

    @patch("src.agents.planner.llm_structured")
    def test_empty_plan(self, mock_llm: MagicMock) -> None:
        mock_llm.return_value = PlannerOutput(steps=[], assumptions=[])
        result = planner_node(_make_state())
        assert result["execution_plan"] == []
        assert "0 step" in result["messages"][0]


# ---------------------------------------------------------------------------
# coder_node
# ---------------------------------------------------------------------------

class TestCoderNode:
    @patch("src.agents.coder.llm_structured")
    def test_generates_file_content(self, mock_llm: MagicMock) -> None:
        mock_llm.return_value = CoderOutput(
            file_path="src/new.py",
            action="create",
            content='print("hello")\n',
        )
        step = ExecutionStep(
            step_id=0, action="create", file_path="src/new.py",
            description="Create new file",
        )
        state = _make_state(execution_plan=[step], current_step_index=0)
        result = coder_node(state)

        assert "src/new.py" in result["file_changes"]
        assert result["file_changes"]["src/new.py"] == 'print("hello")\n'
        assert result["current_step_index"] == 1

    @patch("src.agents.coder.llm_structured")
    def test_str_replace(self, mock_llm: MagicMock) -> None:
        mock_llm.return_value = CoderOutput(
            file_path="src/main.py",
            action="str_replace",
            old_str="old code",
            new_str="new code",
        )
        step = ExecutionStep(
            step_id=0, action="modify", file_path="src/main.py",
            description="Modify main",
        )
        state = _make_state(execution_plan=[step], current_step_index=0)
        result = coder_node(state)

        assert len(result["str_replacements"]) == 1
        assert result["str_replacements"][0].old_str == "old code"
        assert result["current_step_index"] == 1

    @patch("src.agents.coder.llm_structured")
    def test_needs_more_context(self, mock_llm: MagicMock) -> None:
        mock_llm.return_value = CoderOutput(
            file_path="src/main.py",
            action="str_replace",
            needs_more_context=True,
            notes="Need to read the file first",
        )
        step = ExecutionStep(
            step_id=0, action="modify", file_path="src/main.py",
            description="Modify main",
        )
        state = _make_state(execution_plan=[step], current_step_index=0)
        result = coder_node(state)

        # Should NOT advance current_step_index
        assert "current_step_index" not in result
        assert "needs more context" in result["messages"][0]

    def test_no_steps_remaining(self) -> None:
        state = _make_state(execution_plan=[], current_step_index=0)
        result = coder_node(state)
        assert "no more steps" in result["messages"][0]
        assert "current_step_index" not in result

    @patch("src.agents.coder.llm_structured")
    def test_passes_validation_errors_as_context(self, mock_llm: MagicMock) -> None:
        mock_llm.return_value = CoderOutput(
            file_path="src/main.py",
            action="create",
            content="fixed code",
        )
        step = ExecutionStep(
            step_id=0, action="create", file_path="src/main.py",
            description="Fix code",
        )
        state = _make_state(
            execution_plan=[step],
            current_step_index=0,
            validation_errors=["SyntaxError at line 5"],
        )
        result = coder_node(state)

        # Verify the LLM was called with the error context
        call_args = mock_llm.call_args
        user_prompt = call_args.kwargs.get("user_prompt", call_args[1].get("user_prompt", ""))
        assert "Previous errors" in user_prompt or "SyntaxError" in user_prompt


# ---------------------------------------------------------------------------
# reviewer_node
# ---------------------------------------------------------------------------

class TestReviewerNode:
    @patch("src.agents.reviewer.run_linter_or_test")
    @patch("src.agents.reviewer.llm_structured")
    def test_all_passed_routes_to_end(self, mock_llm: MagicMock, mock_lint: MagicMock) -> None:
        mock_lint.return_value = ValidationResult(file_path="src/main.py", passed=True)
        mock_llm.return_value = ReviewerOutput(
            passed=True,
            results=[ValidationResult(file_path="src/main.py", passed=True)],
        )
        state = _make_state(
            file_changes={"src/main.py": "content"},
        )
        result = reviewer_node(state)

        assert result.goto == "__end__"
        assert result.update["success"] is True
        assert "Modified" in result.update["summary"]

    @patch("src.agents.reviewer.run_linter_or_test")
    @patch("src.agents.reviewer.llm_structured")
    def test_failure_retries_when_under_limit(self, mock_llm: MagicMock, mock_lint: MagicMock) -> None:
        mock_lint.return_value = ValidationResult(file_path="src/main.py", passed=True)
        mock_llm.return_value = ReviewerOutput(
            passed=False,
            error_summary="Syntax error",
            suggested_fix="Fix indentation",
        )
        state = _make_state(
            file_changes={"src/main.py": "bad code"},
            retry_count=0,
        )
        result = reviewer_node(state)

        assert result.goto == "coder"
        assert result.update["retry_count"] == 1
        assert result.update["current_step_index"] == 0
        assert result.update["file_changes"] == {}
        assert result.update["str_replacements"] == []

    @patch("src.agents.reviewer.run_linter_or_test")
    @patch("src.agents.reviewer.llm_structured")
    def test_failure_gives_up_at_max_retries(self, mock_llm: MagicMock, mock_lint: MagicMock) -> None:
        mock_lint.return_value = ValidationResult(file_path="src/main.py", passed=True)
        mock_llm.return_value = ReviewerOutput(
            passed=False,
            error_summary="Still broken",
        )
        state = _make_state(
            file_changes={"src/main.py": "bad code"},
            retry_count=MAX_RETRIES,
        )
        result = reviewer_node(state)

        assert result.goto == "__end__"
        assert result.update["success"] is False
        assert "giving up" in result.update["messages"][0]

    @patch("src.agents.reviewer.run_linter_or_test")
    @patch("src.agents.reviewer.llm_structured")
    def test_empty_changes_passes(self, mock_llm: MagicMock, mock_lint: MagicMock) -> None:
        mock_llm.return_value = ReviewerOutput(passed=True)
        state = _make_state()
        result = reviewer_node(state)

        assert result.goto == "__end__"
        assert result.update["success"] is True
        # No files to validate, so lint should not be called
        mock_lint.assert_not_called()

    @patch("src.agents.reviewer.run_linter_or_test")
    @patch("src.agents.reviewer.llm_structured")
    def test_deduplicates_validation_results(self, mock_llm: MagicMock, mock_lint: MagicMock) -> None:
        """Tool and LLM results for the same file should be deduplicated."""
        mock_lint.return_value = ValidationResult(file_path="src/main.py", passed=True)
        mock_llm.return_value = ReviewerOutput(
            passed=True,
            results=[ValidationResult(file_path="src/main.py", passed=True)],
        )
        state = _make_state(
            file_changes={"src/main.py": "valid python"},
        )
        result = reviewer_node(state)

        # Should have exactly one result for src/main.py
        file_paths = [r.file_path for r in result.update["validation_results"]]
        assert file_paths.count("src/main.py") == 1

    @patch("src.agents.reviewer.run_linter_or_test")
    @patch("src.agents.reviewer.llm_structured")
    def test_validation_error_accumulates(self, mock_llm: MagicMock, mock_lint: MagicMock) -> None:
        """On retry, validation_errors should accumulate via the reducer."""
        mock_lint.return_value = ValidationResult(file_path="src/main.py", passed=True)
        mock_llm.return_value = ReviewerOutput(
            passed=False,
            error_summary="Import error",
        )
        state = _make_state(
            file_changes={"src/main.py": "bad"},
            retry_count=1,
            validation_errors=["Previous error"],
        )
        result = reviewer_node(state)

        # The Command update should contain the new error (reducer will append)
        assert "Import error" in result.update["validation_errors"][0]
        assert result.update["retry_count"] == 2
