"""Safe, atomic file-system operations for OpenBuff.

All public helpers accept a *workspace_path* parameter and refuse to operate on
paths that escape the workspace (directory-traversal protection).  Every write
is atomic: content is written to a temporary file first, then renamed into
place so that a crash mid-write never corrupts the target file.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve_and_validate(file_path: str, workspace_path: str) -> Path:
    """Resolve *file_path* relative to *workspace_path* and ensure it stays
    inside the workspace directory tree.

    Raises ``ValueError`` if the resolved path escapes the workspace.
    """
    ws = Path(workspace_path).resolve()
    target = (ws / file_path).resolve()

    # Ensure target is *under* workspace (or is the workspace itself)
    if not (target == ws or str(target).startswith(str(ws) + os.sep)):
        raise ValueError(
            f"Path traversal detected: '{file_path}' resolves to "
            f"'{target}' which is outside workspace '{ws}'."
        )
    return target


def _atomic_write(target: Path, content: str) -> None:
    """Write *content* to *target* atomically via a temp-file + rename."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        # os.replace is atomic on POSIX and best-effort on Windows
        os.replace(tmp_path, target)
    except BaseException:
        # Clean up the temp file on failure
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def read_file(file_path: str, workspace_path: str = ".") -> str:
    """Read and return the full text content of *file_path*.

    Parameters
    ----------
    file_path:
        Relative path from the workspace root.
    workspace_path:
        Root directory that bounds all file operations.

    Returns
    -------
    str
        The file contents (UTF-8 decoded).

    Raises
    ------
    ValueError
        If the resolved path escapes the workspace.
    FileNotFoundError
        If the file does not exist.
    """
    target = _resolve_and_validate(file_path, workspace_path)
    return target.read_text(encoding="utf-8")


def write_file(file_path: str, content: str, workspace_path: str = ".") -> None:
    """Atomically write *content* to *file_path*, creating parent dirs as
    needed.

    Parameters
    ----------
    file_path:
        Relative path from the workspace root.
    content:
        The full file content to write.
    workspace_path:
        Root directory that bounds all file operations.

    Raises
    ------
    ValueError
        If the resolved path escapes the workspace.
    """
    target = _resolve_and_validate(file_path, workspace_path)
    _atomic_write(target, content)


def str_replace_file(
    file_path: str,
    old_str: str,
    new_str: str,
    workspace_path: str = ".",
) -> bool:
    """Replace the first occurrence of *old_str* with *new_str* in the file.

    Returns ``True`` on success.  Returns ``False`` if *old_str* was not found
    (the file is **not** modified in that case — idempotent).

    Parameters
    ----------
    file_path:
        Relative path from the workspace root.
    old_str:
        The exact substring to find and replace.
    new_str:
        The replacement string.
    workspace_path:
        Root directory that bounds all file operations.

    Raises
    ------
    ValueError
        If the resolved path escapes the workspace, or if *old_str* is empty.
    FileNotFoundError
        If the target file does not exist.
    """
    if not old_str:
        raise ValueError("old_str must not be empty.")

    target = _resolve_and_validate(file_path, workspace_path)
    original = target.read_text(encoding="utf-8")

    if old_str not in original:
        # Idempotent: nothing to do, caller can re-read and try again
        return False

    updated = original.replace(old_str, new_str, 1)  # replace first occurrence only
    _atomic_write(target, updated)
    return True
