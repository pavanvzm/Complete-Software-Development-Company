"""Validation tools for OpenBuff.

Provides a generic ``run_linter_or_test`` helper that inspects a file and
runs the most appropriate validation command (syntax check, linter, or test
runner).  Returns a structured result so the Reviewer Agent can decide
whether to approve or trigger a retry.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from src.models.state import ValidationResult


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Commands to try, in priority order.  Each entry is
#   (file_extension, command_template)
# where ``{file}`` is substituted with the absolute file path.
_LINTER_COMMANDS: list[tuple[str, list[str]]] = [
    # Python
    (".py", [sys.executable, "-m", "py_compile", "{file}"]),
    # JavaScript / TypeScript — use node --check if available
    (".js", ["node", "--check", "{file}"]),
    (".ts", ["npx", "--yes", "tsc", "--noEmit"]),
]


def _detect_command(file_path: Path) -> list[str] | None:
    """Return the validation command for *file_path*, or ``None`` if no
    built-in check is available for this file type.
    """
    suffix = file_path.suffix.lower()
    for ext, cmd_template in _LINTER_COMMANDS:
        if suffix == ext:
            return [part.replace("{file}", str(file_path)) for part in cmd_template]
    return None


def _syntax_check(file_path: Path) -> ValidationResult | None:
    """Quick Python-only syntax check via ``ast.parse``.

    Returns ``None`` for non-Python files so the caller can skip it.
    This is faster than ``py_compile`` and doesn't execute module-level code.
    """
    if file_path.suffix.lower() != ".py":
        return None

    try:
        source = file_path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(file_path))
        return None  # passed
    except SyntaxError as exc:
        return ValidationResult(
            file_path=str(file_path),
            passed=False,
            error_output=f"SyntaxError: {exc.msg} (line {exc.lineno})",
        )
    except FileNotFoundError:
        return ValidationResult(
            file_path=str(file_path),
            passed=False,
            error_output=f"File not found: {file_path}",
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_linter_or_test(
    file_path: str,
    workspace_path: str = ".",
    custom_command: str | None = None,
) -> ValidationResult:
    """Run the best available linter / syntax-check for *file_path*.

    For Python files, runs both ``py_compile`` *and* ``ast.parse`` to catch
    syntax errors early.

    Parameters
    ----------
    file_path:
        Relative path from the workspace root.
    workspace_path:
        Root directory that bounds file operations.
    custom_command:
        Optional shell command to run instead of the auto-detected one.
        ``{file}`` will be replaced with the absolute path.

    Returns
    -------
    ValidationResult
        ``passed=True`` when all checks exit 0; ``passed=False`` with
        ``error_output`` populated on failure.
    """
    ws = Path(workspace_path).resolve()
    target = (ws / file_path).resolve()

    # Quick syntax check for Python (catches issues before running linter)
    if target.suffix.lower() == ".py":
        syntax_result = _syntax_check(target)
        if syntax_result is not None:
            return syntax_result

    # Build the linter command
    if custom_command:
        cmd_str = custom_command.replace("{file}", str(target))
        cmd = ["bash", "-c", cmd_str]
    else:
        detected = _detect_command(target)
        if detected is None:
            # No built-in validator — assume pass (nothing to check)
            return ValidationResult(
                file_path=file_path,
                passed=True,
                error_output="",
            )
        cmd = detected

    # Execute
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(ws),
        )
        if result.returncode == 0:
            return ValidationResult(
                file_path=file_path,
                passed=True,
                error_output="",
            )
        return ValidationResult(
            file_path=file_path,
            passed=False,
            error_output=result.stderr.strip() or result.stdout.strip(),
        )
    except subprocess.TimeoutExpired:
        return ValidationResult(
            file_path=file_path,
            passed=False,
            error_output="Validation command timed out after 30 seconds.",
        )
    except FileNotFoundError as exc:
        return ValidationResult(
            file_path=file_path,
            passed=False,
            error_output=f"Validator not found: {exc}",
        )


def run_syntax_check(
    file_path: str,
    workspace_path: str = ".",
) -> ValidationResult:
    """Standalone quick syntax check via ``ast.parse``.

    Useful when you want to validate without running the full linter pipeline.
    """
    ws = Path(workspace_path).resolve()
    target = (ws / file_path).resolve()

    if target.suffix.lower() != ".py":
        return ValidationResult(
            file_path=file_path,
            passed=True,
            error_output="Syntax check only supports .py files.",
        )

    try:
        source = target.read_text(encoding="utf-8")
        ast.parse(source, filename=str(target))
        return ValidationResult(file_path=file_path, passed=True, error_output="")
    except SyntaxError as exc:
        return ValidationResult(
            file_path=file_path,
            passed=False,
            error_output=f"SyntaxError: {exc.msg} (line {exc.lineno})",
        )
    except FileNotFoundError:
        return ValidationResult(
            file_path=file_path,
            passed=False,
            error_output=f"File not found: {file_path}",
        )
