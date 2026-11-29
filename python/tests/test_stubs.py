"""The type stubs match the package: the same public names and parameters."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import topolab_ot as ot
from topolab_ot import _native

PACKAGE = Path(ot.__file__).resolve().parent


def stub_functions(name):
    tree = ast.parse((PACKAGE / name).read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            a = node.args
            out[node.name] = ([x.arg for x in a.posonlyargs + a.args], [x.arg for x in a.kwonlyargs])
    return out, {n.name for n in tree.body if isinstance(n, ast.ClassDef)}


def test_package_stubs():
    functions, classes = stub_functions("__init__.pyi")
    public = {n for n in ot.__all__ if n != "__version__"}
    assert set(functions) | classes == public
    for name, (positional, keyword) in functions.items():
        sig = inspect.signature(getattr(ot, name))
        assert [p.name for p in sig.parameters.values() if p.kind is p.POSITIONAL_OR_KEYWORD] == positional, name
        assert [p.name for p in sig.parameters.values() if p.kind is p.KEYWORD_ONLY] == keyword, name
    for name in classes:
        tree = ast.parse((PACKAGE / "__init__.pyi").read_text())
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
        fields = [s.target.id for s in node.body if isinstance(s, ast.AnnAssign)]
        assert fields == [f.name for f in __import__("dataclasses").fields(getattr(ot, name))], name


def test_native_stubs():
    functions, _ = stub_functions("_native.pyi")
    names = {n for n in dir(_native) if not n.startswith("_") and callable(getattr(_native, n))}
    assert set(functions) == names
    assert (PACKAGE / "py.typed").exists()
