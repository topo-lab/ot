"""The committed Python API reference (docs-site/content/api/python.md) is what
scripts/api_reference.py produces from the installed package's docstrings.

Skipped where the docs or the script are absent (the sdist).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import topolab_ot as ot

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "python" / "scripts" / "api_reference.py"
PAGE = ROOT / "docs-site" / "content" / "api" / "python.md"

if not SCRIPT.is_file() or not PAGE.parent.is_dir():
    pytest.skip("the docs content or the generator is not here", allow_module_level=True)


def generator():
    spec = importlib.util.spec_from_file_location("api_reference", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_page_is_generated_from_the_docstrings():
    page = generator().render()
    assert PAGE.read_text() == page, "the API reference differs from the docstrings: run python python/scripts/api_reference.py"


def test_every_public_name_has_an_entry():
    text = PAGE.read_text()
    for name in ot.__all__:
        assert f"### `{name}`" in text, name
