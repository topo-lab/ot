"""The Python side of the docs site's API reference, from the installed package.

    python scripts/api_reference.py          # write docs-site/content/_reference/python.json
    python scripts/api_reference.py --check  # exit 1 when the committed file differs

Run it with the interpreter that has ``topolab_ot`` installed. The file
describes every name in ``topolab_ot.__all__``: each function's signature (the
parameter names and kinds of ``inspect.signature``, the types of the package's
stub ``__init__.pyi``, the defaults of the stub, or the function's own where the
stub writes ``...``), each result class's fields, and the text of their
docstrings (Google style: ``Args``, ``Returns``, ``Raises``, ``References``,
``Attributes``) in Markdown, with the ``[n]`` citations as the site's
``[@slug]`` and ``:func:`` roles as ``#py:name`` links. The docs site's
generator (docs-site/scripts/api-reference.mjs) merges it with the TypeScript
declarations and the Rust crate into the one API reference page.
``tests/test_api_reference.py`` fails when the committed file differs from what
this produces.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import re
import sys
from pathlib import Path

import topolab_ot as ot

PAGE = Path(__file__).resolve().parents[2] / "docs-site" / "content" / "_reference" / "python.json"
SECTIONS = ("Args", "Returns", "Raises", "References", "Attributes")
WIDTH = 88



# ---------------------------------------------------------------- the stub


STUB = Path(ot.__file__).resolve().parent / "__init__.pyi"
STUB_SOURCE = STUB.read_text()


def src(node: ast.AST) -> str:
    """A node of the stub as the stub spells it."""
    text = ast.get_source_segment(STUB_SOURCE, node)
    assert text is not None
    return text


def stub() -> tuple[dict[str, ast.FunctionDef], dict[str, ast.ClassDef], dict[str, str]]:
    """The functions, classes and annotated names of the installed package's ``__init__.pyi``."""
    tree = ast.parse(STUB_SOURCE)
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    names = {n.target.id: src(n.annotation) for n in tree.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    return functions, classes, names


def default(stub_node: ast.expr | None, value: object) -> str:
    if stub_node is not None and not (isinstance(stub_node, ast.Constant) and stub_node.value is Ellipsis):
        return src(stub_node)
    if isinstance(value, float) and math.isinf(value):
        return "math.inf" if value > 0 else "-math.inf"
    return repr(value)


def signature(name: str, fn: object, node: ast.FunctionDef) -> str:
    a = node.args
    annotations = {x.arg: x.annotation for x in a.posonlyargs + a.args + a.kwonlyargs}
    positional = a.posonlyargs + a.args
    stub_defaults = dict(zip([x.arg for x in positional][len(positional) - len(a.defaults) :], a.defaults))
    stub_defaults.update({x.arg: d for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None})
    parts: list[str] = []
    star = False
    for p in inspect.signature(fn).parameters.values():
        if p.kind is p.KEYWORD_ONLY and not star:
            parts.append("*")
            star = True
        text = p.name
        if annotations.get(p.name) is not None:
            text += f": {src(annotations[p.name])}"
        if p.default is not p.empty:
            text += f" = {default(stub_defaults.get(p.name), p.default)}"
        parts.append(text)
    returns = f" -> {src(node.returns)}" if node.returns is not None else ""
    one_line = f"{name}({', '.join(parts)}){returns}"
    if len(one_line) <= WIDTH:
        return one_line
    return f"{name}(\n" + "".join(f"    {p},\n" for p in parts) + f"){returns}"


# ---------------------------------------------------------------- docstrings


def parse(doc: str) -> tuple[list[str], dict[str, list[tuple[str, str]] | str]]:
    """A Google-style docstring: its paragraphs, and its sections (entries, or text for Returns)."""
    body: list[str] = []
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in doc.split("\n"):
        head = re.fullmatch(r"(\w+):", line)
        if head and head.group(1) in SECTIONS:
            current = sections.setdefault(head.group(1), [])
            continue
        if current is None:
            body.append(line)
        else:
            current.append(line)
    paragraphs = [" ".join(s.strip() for s in p.split("\n")) for p in "\n".join(body).strip().split("\n\n") if p.strip()]
    out: dict[str, list[tuple[str, str]] | str] = {}
    for title, lines in sections.items():
        if title == "Returns":
            out[title] = " ".join(s.strip() for s in lines if s.strip())
            continue
        entries: list[list[str]] = []
        for line in lines:
            if not line.strip():
                continue
            if title == "References":
                entries.append([line.strip()])
            elif not line.startswith("        "):
                key, _, text = line.strip().partition(":")
                entries.append([key.strip(), text.strip()])
            else:
                entries[-1][1] += " " + line.strip()
        if title == "References":
            out[title] = [tuple(e[0].split(" ", 1)) for e in entries]  # type: ignore[misc]
        else:
            out[title] = [(e[0], e[1]) for e in entries]
    return paragraphs, out


TOKEN = re.compile(r":(?:func|class|meth|attr|data):`(?P<role>[^`]+)`|``(?P<code>.+?)``|\[(?P<cite>\d+(?:, \d+)*)\]")


def markdown(text: str, refs: dict[str, str], cell: bool = False) -> str:
    """reStructuredText inline markup to Markdown; ``[n]`` to the site's ``[@slug]`` citations."""
    out = []
    at = 0
    for m in TOKEN.finditer(text):
        out.append(re.sub(r"([*_<\\])", r"\\\1", text[at : m.start()]))
        at = m.end()
        if m.group("role"):
            name = m.group("role").lstrip("~").split(".")[-1]
            out.append(f"[`{name}`](#py:{name})")
        elif m.group("code"):
            out.append(f"`{m.group('code')}`")
        else:
            numbers = m.group("cite").split(", ")
            missing = [n for n in numbers if n not in refs]
            if missing:
                raise SystemExit(f"citation [{', '.join(missing)}] is not in the docstring's References: {text!r}")
            out.append("[" + "; ".join(f"@{refs[n]}" for n in numbers) + "]")
    out.append(re.sub(r"([*_<\\])", r"\\\1", text[at:]))
    md = "".join(out)
    return md.replace("|", "\\|") if cell else md


def references(sections: dict) -> dict[str, str]:
    refs = {}
    for number, url in sections.get("References", []):
        anchor = url.rsplit("#", 1)
        if len(anchor) != 2 or not url.startswith("https://topolab.ai/ot/docs/references/"):
            raise SystemExit(f"a reference is not a link to the References page: {number} {url}")
        refs[number.strip("[]")] = anchor[1]
    return refs


def value(stub_node: ast.expr | None, v: object) -> dict:
    """A default as the generator compares it: its type and value (``inf`` spelled out, JSON has none)."""
    if v is None:
        return {"type": "none"}
    if isinstance(v, bool):
        return {"type": "bool", "value": v}
    if isinstance(v, (int, float)):
        if isinstance(v, float) and math.isinf(v):
            return {"type": "number", "value": "inf" if v > 0 else "-inf"}
        return {"type": "number", "value": v}
    if isinstance(v, str):
        return {"type": "string", "value": v}
    raise SystemExit(f"a default of a type the reference does not compare: {v!r}")


def parameters(fn: object, node: ast.FunctionDef) -> list[dict]:
    a = node.args
    positional = a.posonlyargs + a.args
    stub_defaults = dict(zip([x.arg for x in positional][len(positional) - len(a.defaults) :], a.defaults))
    stub_defaults.update({x.arg: d for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None})
    annotations = {x.arg: x.annotation for x in positional + a.kwonlyargs}
    out = []
    for p in inspect.signature(fn).parameters.values():
        entry: dict = {
            "name": p.name,
            "kind": "keyword" if p.kind is p.KEYWORD_ONLY else "positional",
            "type": src(annotations[p.name]) if annotations.get(p.name) is not None else None,
        }
        if p.default is not p.empty:
            entry["default"] = default(stub_defaults.get(p.name), p.default)
            entry["value"] = value(stub_defaults.get(p.name), p.default)
        out.append(entry)
    return out


def function_entry(name: str, node: ast.FunctionDef) -> dict:
    fn = getattr(ot, name)
    paragraphs, sections = parse(inspect.getdoc(fn) or "")
    refs = references(sections)
    args: dict[str, str] = {}
    for keys, text in sections.get("Args", []):
        for key in keys.split(", "):
            args[key] = markdown(text, refs)
    return {
        "signature": signature(name, fn, node),
        "parameters": parameters(fn, node),
        "returns": src(node.returns) if node.returns is not None else None,
        "doc": [markdown(p, refs) for p in paragraphs],
        "args": args,
        "result": markdown(sections["Returns"], refs) if sections.get("Returns") else None,
        "raises": [[k, markdown(v, refs)] for k, v in sections.get("Raises", [])],
        "references": list(refs.values()),
    }


def class_entry(name: str, node: ast.ClassDef) -> dict:
    paragraphs, sections = parse(inspect.getdoc(getattr(ot, name)) or "")
    refs = references(sections)
    types = {n.target.id: src(n.annotation) for n in node.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    described = dict(sections.get("Attributes", []))
    if set(described) != set(types):
        raise SystemExit(f"{name}: the docstring's Attributes {sorted(described)} are not the stub's fields {sorted(types)}")
    return {
        "doc": [markdown(p, refs) for p in paragraphs],
        "fields": [{"name": k, "type": t, "doc": markdown(described[k], refs)} for k, t in types.items()],
        "references": list(refs.values()),
    }


def render() -> str:
    functions, classes, names = stub()
    public = list(ot.__all__)
    left = set(public) - set(classes) - set(functions) - set(names)
    if left:
        raise SystemExit(f"names of __all__ the stub does not declare: {sorted(left)}")
    data = {
        "$comment": "Generated by python/scripts/api_reference.py from the installed topolab_ot; edit the docstrings and run it, never this file.",
        "module": "topolab_ot",
        "all": public,
        "functions": {n: function_entry(n, functions[n]) for n in sorted((n for n in public if n in functions), key=str.lower)},
        "classes": {n: class_entry(n, classes[n]) for n in sorted((n for n in public if n in classes), key=str.lower)},
        "variables": {n: {"type": names[n]} for n in sorted((n for n in public if n in names), key=str.lower)},
    }
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str]) -> int:
    page = render()
    if argv == ["--check"]:
        if not PAGE.exists() or PAGE.read_text() != page:
            print(f"{PAGE.name} differs from the package: run python scripts/api_reference.py", file=sys.stderr)
            return 1
        return 0
    if argv:
        print(__doc__, file=sys.stderr)
        return 2
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(page)
    print(f"wrote {PAGE}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
