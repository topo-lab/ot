"""Every Python block of the docs site (docs-site/content/) runs and prints what its comments say.

A ``print(...)`` line ends in ``# <text>``, the line it prints; a block prints
those lines, in order, and nothing else. The generated API reference
(``api/index.mdx``) holds signatures, not programs; its Python side is checked
by ``test_api_reference.py`` instead. Skipped where the docs are absent (the sdist).
"""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

CONTENT = Path(__file__).resolve().parents[2] / "docs-site" / "content"
GENERATED = {"api/index.mdx"}

if not CONTENT.is_dir():
    pytest.skip("the docs content is not here", allow_module_level=True)


def pages() -> list[Path]:
    out = []
    for p in sorted(CONTENT.rglob("*.md*")):
        rel = p.relative_to(CONTENT)
        if p.suffix in (".md", ".mdx") and not any(part.startswith(("_", ".")) for part in rel.parts):
            if rel.as_posix() not in GENERATED:
                out.append(p)
    return out


def python_blocks(text: str) -> list[tuple[int, str]]:
    """The ```python blocks of a page, with the line number of their first line."""
    lines = text.split("\n")
    out = []
    i = 0
    while i < len(lines):
        fence = re.match(r"^```(\S*)", lines[i])
        if not fence:
            i += 1
            continue
        j = i + 1
        while j < len(lines) and lines[j] != "```":
            j += 1
        if fence.group(1) == "python":
            out.append((i + 2, "\n".join(lines[i + 1 : j])))
        i = j + 1
    return out


def expected_output(code: str) -> list[str]:
    out = []
    for line in code.split("\n"):
        if "print(" not in line:
            continue
        at = line.find("  # ", line.index("print("))
        assert at != -1, f"a print without a comment of what it prints: {line.strip()}"
        out.append(line[at + 4 :])
    return out


BLOCKS = [(p.relative_to(CONTENT).as_posix(), line, code) for p in pages() for line, code in python_blocks(p.read_text())]


def test_the_docs_have_python_blocks():
    assert len(BLOCKS) >= 10, BLOCKS


@pytest.mark.parametrize(("page", "line", "code"), BLOCKS, ids=[f"{p}:{n}" for p, n, _ in BLOCKS])
def test_block(page, line, code):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, f"{page} line {line}", "exec"), {"__name__": "__docs__"})
    assert out.getvalue().splitlines() == expected_output(code)
