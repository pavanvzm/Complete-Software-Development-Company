"""Tests for src/tools/file_tools.py — safe file operations."""

from __future__ import annotations

import pytest
from pathlib import Path

from src.tools.file_tools import (
    read_file,
    write_file,
    str_replace_file,
    _resolve_and_validate,
)


# ---------------------------------------------------------------------------
# read_file
# ---------------------------------------------------------------------------

class TestReadFile:
    def test_reads_existing_file(self, tmp_workspace: Path) -> None:
        content = read_file("src/main.py", str(tmp_workspace))
        assert "def greet(name: str)" in content
        assert "Hello" in content

    def test_raises_on_missing_file(self, tmp_workspace: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_file("src/nonexistent.py", str(tmp_workspace))

    def test_raises_on_traversal(self, tmp_workspace: Path) -> None:
        with pytest.raises(ValueError, match="traversal"):
            read_file("../../etc/passwd", str(tmp_workspace))


# ---------------------------------------------------------------------------
# write_file
# ---------------------------------------------------------------------------

class TestWriteFile:
    def test_creates_new_file(self, tmp_workspace: Path) -> None:
        write_file("src/new.py", 'print("hello")\n', str(tmp_workspace))
        assert read_file("src/new.py", str(tmp_workspace)) == 'print("hello")\n'

    def test_overwrites_existing_file(self, tmp_workspace: Path) -> None:
        write_file("src/main.py", "# rewritten\n", str(tmp_workspace))
        assert read_file("src/main.py", str(tmp_workspace)) == "# rewritten\n"

    def test_creates_parent_directories(self, tmp_workspace: Path) -> None:
        write_file("a/b/c.txt", "nested", str(tmp_workspace))
        assert read_file("a/b/c.txt", str(tmp_workspace)) == "nested"

    def test_raises_on_traversal(self, tmp_workspace: Path) -> None:
        with pytest.raises(ValueError, match="traversal"):
            write_file("../../../evil.py", "bad", str(tmp_workspace))

    def test_write_file_content_matches(self, tmp_workspace: Path) -> None:
        """Written content is read back exactly."""
        write_file("partial.txt", "full content", str(tmp_workspace))
        assert read_file("partial.txt", str(tmp_workspace)) == "full content"


# ---------------------------------------------------------------------------
# str_replace_file
# ---------------------------------------------------------------------------

class TestStrReplaceFile:
    def test_replaces_first_occurrence(self, tmp_workspace: Path) -> None:
        write_file("test.txt", "aaa bbb aaa", str(tmp_workspace))
        result = str_replace_file("test.txt", "aaa", "xxx", str(tmp_workspace))
        assert result is True
        content = read_file("test.txt", str(tmp_workspace))
        assert content == "xxx bbb aaa"  # only first occurrence replaced

    def test_returns_false_when_not_found(self, tmp_workspace: Path) -> None:
        write_file("test.txt", "hello world", str(tmp_workspace))
        result = str_replace_file("test.txt", "not_there", "xxx", str(tmp_workspace))
        assert result is False
        # File should be unchanged
        assert read_file("test.txt", str(tmp_workspace)) == "hello world"

    def test_raises_on_empty_old_str(self, tmp_workspace: Path) -> None:
        write_file("test.txt", "content", str(tmp_workspace))
        with pytest.raises(ValueError, match="empty"):
            str_replace_file("test.txt", "", "new", str(tmp_workspace))

    def test_raises_on_missing_file(self, tmp_workspace: Path) -> None:
        with pytest.raises(FileNotFoundError):
            str_replace_file("nope.txt", "old", "new", str(tmp_workspace))

    def test_raises_on_traversal(self, tmp_workspace: Path) -> None:
        with pytest.raises(ValueError, match="traversal"):
            str_replace_file("../../etc/passwd", "old", "new", str(tmp_workspace))

    def test_multiline_replacement(self, tmp_workspace: Path) -> None:
        original = "line1\nline2\nline3\n"
        write_file("multi.py", original, str(tmp_workspace))
        result = str_replace_file(
            "multi.py", "line2\n", "NEW_LINE\n", str(tmp_workspace)
        )
        assert result is True
        content = read_file("multi.py", str(tmp_workspace))
        assert content == "line1\nNEW_LINE\nline3\n"


# ---------------------------------------------------------------------------
# _resolve_and_validate (internal helper)
# ---------------------------------------------------------------------------

class TestResolveAndValidate:
    def test_valid_path(self, tmp_workspace: Path) -> None:
        result = _resolve_and_validate("src/main.py", str(tmp_workspace))
        assert result.exists()
        assert str(tmp_workspace) in str(result)

    def test_traversal_dotdots(self, tmp_workspace: Path) -> None:
        with pytest.raises(ValueError, match="traversal"):
            _resolve_and_validate("../../etc/passwd", str(tmp_workspace))

    def test_workspace_itself_is_valid(self, tmp_workspace: Path) -> None:
        result = _resolve_and_validate(".", str(tmp_workspace))
        assert result == tmp_workspace.resolve()
