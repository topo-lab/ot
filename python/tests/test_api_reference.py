"""The committed Python side of the docs' API reference
(docs-site/content/_reference/python.json) is what scripts/api_reference.py
produces from the installed package: its signatures, defaults and docstrings.
The docs site's generator builds the API reference page from it and checks it
against the npm package's declarations (docs-site/test/unit/api-reference.test.ts).

Skipped where the docs or the script are absent (the sdist).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

import topolab_ot as ot

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "python" / "scripts" / "api_reference.py"
DATA = ROOT / "docs-site" / "content" / "_reference" / "python.json"

if not SCRIPT.is_file() or not DATA.parent.is_dir():
    pytest.skip("the docs content or the generator is not here", allow_module_level=True)


def generator():
    spec = importlib.util.spec_from_file_location("api_reference", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_file_is_generated_from_the_package():
    data = generator().render()
    assert DATA.read_text() == data, "python.json differs from the package: run python python/scripts/api_reference.py"


def test_every_public_name_has_an_entry():
    data = json.loads(DATA.read_text())
    described = set(data["functions"]) | set(data["classes"]) | set(data["variables"])
    assert described == set(ot.__all__)
