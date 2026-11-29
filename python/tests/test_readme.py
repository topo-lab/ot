"""The README's example runs and prints what its comments say."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_example():
    text = README.read_text()
    first = text.index("```python")
    assert text[:first].count("```") == 0, "the README opens with the example"
    code = re.search(r"```python\n(.*?)```", text, re.S).group(1)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, str(README), "exec"), {})
    expected = [line.split("# ", 1)[1].split(":")[0].strip() for line in code.splitlines() if line.startswith("print(")]
    assert out.getvalue().splitlines() == expected
