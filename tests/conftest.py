"""Shared fixtures for OpenBuff tests."""

from __future__ import annotations

import pytest
from pathlib import Path


@pytest.fixture
def tmp_workspace(tmp_path: Path) -> Path:
    """Create a temporary workspace directory with a sample file."""
    # Create a sample Python file
    src = tmp_path / "src"
    src.mkdir()
    sample = src / "main.py"
    sample.write_text(
        'def greet(name: str) -> str:\n'
        '    return f"Hello, {name}!"\n'
        '\n'
        'if __name__ == "__main__":\n'
        '    print(greet("World"))\n',
        encoding="utf-8",
    )
    # Create a sample JS file
    js = tmp_path / "app.js"
    js.write_text(
        'function add(a, b) {\n'
        '  return a + b;\n'
        '}\n',
        encoding="utf-8",
    )
    return tmp_path
