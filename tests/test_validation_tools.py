"""Tests for src/tools/validation_tools.py — linter and syntax check."""

from __future__ import annotations

import pytest
from pathlib import Path

from src.tools.validation_tools import (
    run_linter_or_test,
    run_syntax_check,
    _detect_command,
    _syntax_check,
)
from src.models.state import ValidationResult


# ---------------------------------------------------------------------------
# _detect_command (internal)
# ---------------------------------------------------------------------------

class TestDetectCommand:
    def test_python_file(self) -> None:
        cmd = _detect_command(Path("test.py"))
        assert cmd is not None
        assert "py_compile" in " ".join(cmd)

    def test_js_file(self) -> None:
        cmd = _detect_command(Path("app.js"))
        assert cmd is not None
        assert "node" in cmd

    def test_unknown_extension(self) -> None:
        cmd = _detect_command(Path("image.png"))
        assert cmd is None

    def test_uppercase_extension(self) -> None:
        cmd = _detect_command(Path("Test.PY"))
        assert cmd is not None


# ---------------------------------------------------------------------------
# _syntax_check (internal)
# ---------------------------------------------------------------------------

class TestSyntaxCheck:
    def test_valid_python(self, tmp_workspace: Path) -> None:
        result = _syntax_check(tmp_workspace / "src" / "main.py")
        assert result is None  # None means passed

    def test_invalid_python(self, tmp_workspace: Path) -> None:
        bad = tmp_workspace / "bad.py"
        bad.write_text("def foo(\n", encoding="utf-8")
        result = _syntax_check(bad)
        assert result is not None
        assert result.passed is False
        assert "SyntaxError" in result.error_output

    def test_non_python_returns_none(self, tmp_workspace: Path) -> None:
        result = _syntax_check(tmp_workspace / "app.js")
        assert result is None

    def test_missing_file(self, tmp_workspace: Path) -> None:
        result = _syntax_check(tmp_workspace / "nope.py")
        assert result is not None
        assert result.passed is False
        assert "File not found" in result.error_output


# ---------------------------------------------------------------------------
# run_syntax_check (public)
# ---------------------------------------------------------------------------

class TestRunSyntaxCheck:
    def test_valid_python(self, tmp_workspace: Path) -> None:
        result = run_syntax_check("src/main.py", str(tmp_workspace))
        assert result.passed is True

    def test_invalid_python(self, tmp_workspace: Path) -> None:
        bad = tmp_workspace / "bad.py"
        bad.write_text("def foo(\n", encoding="utf-8")
        result = run_syntax_check("bad.py", str(tmp_workspace))
        assert result.passed is False

    def test_non_python_passes(self, tmp_workspace: Path) -> None:
        result = run_syntax_check("app.js", str(tmp_workspace))
        assert result.passed is True

    def test_missing_file(self, tmp_workspace: Path) -> None:
        result = run_syntax_check("nope.py", str(tmp_workspace))
        assert result.passed is False
        assert "File not found" in result.error_output


# ---------------------------------------------------------------------------
# run_linter_or_test (public)
# ---------------------------------------------------------------------------

class TestRunLinterOrTest:
    def test_valid_python(self, tmp_workspace: Path) -> None:
        result = run_linter_or_test("src/main.py", str(tmp_workspace))
        assert result.passed is True

    def test_syntax_error_python(self, tmp_workspace: Path) -> None:
        bad = tmp_workspace / "bad.py"
        bad.write_text("def foo(\n", encoding="utf-8")
        result = run_linter_or_test("bad.py", str(tmp_workspace))
        assert result.passed is False

    def test_unknown_extension_passes(self, tmp_workspace: Path) -> None:
        """No built-in validator for .md files — should pass gracefully."""
        md = tmp_workspace / "README.md"
        md.write_text("# Hello\n", encoding="utf-8")
        result = run_linter_or_test("README.md", str(tmp_workspace))
        assert result.passed is True

    def test_custom_command(self, tmp_workspace: Path) -> None:
        result = run_linter_or_test(
            "src/main.py",
            str(tmp_workspace),
            custom_command="echo 'custom check: {file}'",
        )
        assert result.passed is True

    def test_failing_custom_command(self, tmp_workspace: Path) -> None:
        result = run_linter_or_test(
            "src/main.py",
            str(tmp_workspace),
            custom_command="false",
        )
        assert result.passed is False

    def test_returns_validation_result_type(self, tmp_workspace: Path) -> None:
        result = run_linter_or_test("src/main.py", str(tmp_workspace))
        assert isinstance(result, ValidationResult)
