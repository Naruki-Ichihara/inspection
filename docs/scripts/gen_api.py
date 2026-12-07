"""Generate the API reference (docs/api/*.md) from the numpy-style docstrings.

    python scripts/gen_api.py [out_dir]       # default: docs/api next to this script

One page per public module; the public names are the module's ``__all__``. The docstrings
are the single source: this script only reformats them -- numpy sections (Parameters,
Returns, Raises, Examples) become tables and code blocks, reST markup (``code``,
:func:`...`, :math:`...`, ``.. math::``, ``::`` literal blocks) becomes Markdown, and the
field docstrings of dataclasses (a string literal after the field) become a table.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import re
import sys
import textwrap
from pathlib import Path

# import the package from the source tree, installed or not
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

MODULES = [
    ("inspection.io", "Reading and writing"),
    ("inspection.structure_tensor", "Structure tensor"),
    ("inspection.orientation", "Orientation"),
    ("inspection.segmentation", "Binarisation and splitting"),
    ("inspection.plugin.composites.elastic", "composites.elastic"),
    ("inspection.plugin.composites.material", "composites.material"),
    ("inspection.plugin.composites.shear", "composites.shear"),
    ("inspection.plugin.composites.shear_fit", "composites.shear_fit"),
    ("inspection.plugin.composites.micromechanics", "composites.micromechanics"),
    ("inspection.plugin.composites.compressive_strength", "composites.compressive_strength"),
    ("inspection.plugin.composites.gkm", "composites.gkm"),
    ("inspection.plugin.composites.nsm", "composites.nsm"),
    ("inspection.plugin.insegt.segmenter", "insegt.segmenter"),
    ("inspection.plugin.insegt.features", "insegt.features"),
    ("inspection.plugin.insegt.kmtree", "insegt.kmtree"),
    ("inspection.plugin.insegt.propagation", "insegt.propagation"),
    ("inspection.plugin.ud_fiber_track.pipeline", "ud_fiber_track.pipeline"),
    ("inspection.plugin.ud_fiber_track.tracking", "ud_fiber_track.tracking"),
    ("inspection.plugin.ud_fiber_track.modify", "ud_fiber_track.modify"),
    ("inspection.plugin.ud_fiber_track.reconstruct", "ud_fiber_track.reconstruct"),
    ("inspection.plugin.ud_fiber_track.mesh", "ud_fiber_track.mesh"),
    ("inspection.plugin.ud_fiber_track.periodic", "ud_fiber_track.periodic"),
    ("inspection.plugin.ud_fiber_track.synthetic", "ud_fiber_track.synthetic"),
]
NUMPY_SECTIONS = {"Parameters", "Returns", "Raises", "Examples", "Notes", "See Also"}

# name -> (page slug, anchor), filled before rendering so cross references become links
INDEX: dict[str, tuple[str, str]] = {}


def slug(module: str) -> str:
    return module.replace(".", "-")


# --- inline markup ------------------------------------------------------------------------

_PROTECT = re.compile(r"(``.+?``|:math:`[^`]+`|`[^`]+`)")


def _ref(role: str, target: str) -> str:
    short = target.startswith("~")
    target = target.lstrip("~").lstrip(".")
    name = target.rsplit(".", 1)[-1] if short or role in ("attr",) else target
    label = f"{name}()" if role in ("func", "meth") else name
    key = target.rsplit(".", 1)[-1]
    if key in INDEX and role in ("func", "class", "data", "meth"):
        page, anchor = INDEX[key]
        return f"[`{label}`]({page}#{anchor})"
    if role == "mod" and target.startswith("inspection") and target in dict(MODULES):
        return f"[`{label}`]({slug(target)})"
    return f"`{label}`"


def inline(text: str) -> str:
    """reST inline markup to Markdown; escapes what CommonMark would misread."""
    text = re.sub(r":(func|class|mod|data|attr|meth):`([^`]+)`", lambda m: _ref(*m.groups()), text)
    out = []
    for part in _PROTECT.split(text):
        if part.startswith("``") and part.endswith("``") and len(part) > 4:
            out.append("`" + part[2:-2] + "`")
        elif part.startswith(":math:`"):
            out.append("$" + part[len(":math:`") : -1] + "$")
        elif part.startswith("`"):
            out.append(part)
        else:
            part = part.replace("<", "&lt;")
            part = re.sub(r"(?<=\S)\*|\*(?=\S)", r"\\*", part)
            out.append(part)
    return "".join(out)


# --- block markup ----------------------------------------------------------------------------


def _dedent_block(lines: list[str], start: int) -> tuple[list[str], int]:
    """The indented block starting at lines[start] (blank lines allowed inside)."""
    block, i = [], start
    while i < len(lines) and (not lines[i].strip() or lines[i].startswith((" ", "\t"))):
        block.append(lines[i])
        i += 1
    while block and not block[-1].strip():
        block.pop()
    return textwrap.dedent("\n".join(block)).split("\n"), i


def prose(text: str, heading_level: int = 4) -> str:
    """Free text of a docstring: paragraphs, lists, math blocks, literal blocks, headings."""
    lines = text.split("\n")
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if (
            line.strip()
            and re.fullmatch(r"-{3,}", nxt.strip())
            and len(nxt.strip()) >= len(line.strip())
        ):
            out += ["", "#" * heading_level + " " + line.strip(), ""]
            i += 2
            continue
        if line.strip() == ".. math::":
            block, i = _dedent_block(lines, i + 1)
            out += ["", "$$", *[b for b in block if b.strip()], "$$", ""]
            continue
        if line.rstrip().endswith("::") and not line.strip().startswith(".."):
            head = line.rstrip()[:-1]
            if head.endswith(" :") or head.strip() == ":":
                head = head.rstrip(" :")
            if head.strip():
                out.append(inline(head))
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            block, i = _dedent_block(lines, j)
            lang = "python" if any(b.startswith(("import ", "from ", ">>>")) for b in block) else ""
            out += ["", f"```{lang}", *block, "```", ""]
            continue
        if line.lstrip().startswith(">>>"):
            block = []
            while i < len(lines) and lines[i].strip():
                block.append(re.sub(r"\s+# doctest:.*$", "", lines[i]))
                i += 1
            out += ["", "```python", *textwrap.dedent("\n".join(block)).split("\n"), "```", ""]
            continue
        out.append(inline(line))
        i += 1
    return "\n".join(out)


def _split_sections(doc: str) -> tuple[str, dict[str, list[str]]]:
    lines = doc.split("\n")
    body, sections, current = [], {}, None
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if line.strip() in NUMPY_SECTIONS and re.fullmatch(r"-{3,}", nxt.strip()):
            current = line.strip()
            sections[current] = []
            i += 2
            continue
        (sections[current] if current else body).append(line)
        i += 1
    return "\n".join(body).strip(), sections


def _entries(lines: list[str]) -> list[tuple[str, str]]:
    """``name : type`` / ``name`` items with indented descriptions."""
    items: list[tuple[str, list[str]]] = []
    for line in lines:
        if line.strip() and not line.startswith((" ", "\t")):
            items.append((line.strip(), []))
        elif items:
            items[-1][1].append(line.strip())
    return [(head, " ".join(d for d in desc if d)) for head, desc in items]


def _cell(text: str) -> str:
    return inline(text).replace("|", "\\|")


def render_docstring(doc: str, annotations: dict[str, str] | None = None) -> str:
    annotations = annotations or {}
    body, sections = _split_sections(doc)
    out = [prose(body)] if body else []
    if "Parameters" in sections:
        rows = []
        for head, desc in _entries(sections["Parameters"]):
            name, _, typ = head.partition(" : ")
            typ = typ or annotations.get(name.split(",")[0].strip(), "")
            names = ", ".join(f"`{n.strip()}`" for n in name.split(","))
            rows.append(f"| {names} | {_cell(typ)} | {_cell(desc)} |")
        out += ["", "**Parameters**", "", "| Name | Type | Description |", "|---|---|---|", *rows]
    if "Returns" in sections:
        rows = []
        for head, desc in _entries(sections["Returns"]):
            name, sep, typ = head.partition(" : ")
            label = f"`{name}` : {_cell(typ)}" if sep else _cell(head)
            rows.append(f"| {label} | {_cell(desc)} |")
        out += ["", "**Returns**", "", "| Value | Description |", "|---|---|", *rows]
    if "Raises" in sections:
        rows = [f"| `{h}` | {_cell(d)} |" for h, d in _entries(sections["Raises"])]
        out += ["", "**Raises**", "", "| Exception | Condition |", "|---|---|", *rows]
    for name in ("Notes", "See Also"):
        if name in sections:
            out += ["", f"**{name}**", "", prose(textwrap.dedent("\n".join(sections[name])))]
    if "Examples" in sections:
        out += ["", "**Examples**", "", prose(textwrap.dedent("\n".join(sections["Examples"])))]
    return "\n".join(out).strip()


# --- objects -------------------------------------------------------------------------------


def _field_docs(cls) -> dict[str, str]:
    """Docstrings written as a string literal after each dataclass field."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(cls)))
    except (OSError, TypeError):
        return {}
    body = tree.body[0].body
    docs = {}
    for a, b in zip(body, body[1:], strict=False):
        if (
            isinstance(a, ast.AnnAssign)
            and isinstance(a.target, ast.Name)
            and isinstance(b, ast.Expr)
            and isinstance(b.value, ast.Constant)
            and isinstance(b.value.value, str)
        ):
            docs[a.target.id] = " ".join(inspect.cleandoc(b.value.value).split())
    return docs


def _annotations(obj) -> dict[str, str]:
    try:
        params = inspect.signature(obj).parameters.values()
    except (TypeError, ValueError):
        return {}
    return {p.name: _annotation(p.annotation) for p in params if p.annotation is not p.empty}


def _annotation(a) -> str:
    return a if isinstance(a, str) else inspect.formatannotation(a)


def _default(v) -> str:
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return f"{type(v).__name__}()"  # a settings object at its defaults
    return repr(v)


def _signature(name: str, obj, is_class: bool = False) -> str:
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return f"{name}(...)"
    parts, star_done = [], False
    for p in sig.parameters.values():
        if p.kind is p.KEYWORD_ONLY and not star_done:
            parts.append("*")
            star_done = True
        s = p.name
        if p.annotation is not p.empty:
            s += f": {_annotation(p.annotation)}"
        if p.default is not p.empty:
            s += (
                f" = {_default(p.default)}"
                if p.annotation is not p.empty
                else f"={_default(p.default)}"
            )
        parts.append(s)
    ret = ""
    if not is_class and sig.return_annotation is not sig.empty:
        ret = f" -> {_annotation(sig.return_annotation)}"
    out = f"{name}({', '.join(parts)}){ret}"
    if len(out) > 88:  # one parameter per line
        out = f"{name}(\n" + "".join(f"    {s},\n" for s in parts) + f"){ret}"
    return out


def render_object(name: str, obj) -> str:
    out = []
    if inspect.isclass(obj):
        kind = "exception" if issubclass(obj, BaseException) else "class"
        out += [f"### {name}", "", f"*{kind}*", ""]
        if dataclasses.is_dataclass(obj):
            out += ["```python", f"class {_signature(name, obj, is_class=True)}", "```", ""]
        doc = inspect.getdoc(obj) or ""
        if doc and not doc.startswith(f"{name}("):
            out.append(render_docstring(doc))
        if dataclasses.is_dataclass(obj):
            fdocs = _field_docs(obj)
            rows = []
            for f in dataclasses.fields(obj):
                typ = (
                    f.type if isinstance(f.type, str) else getattr(f.type, "__name__", str(f.type))
                )
                default = ""
                if f.default is not dataclasses.MISSING:
                    default = f"`{f.default!r}`"
                rows.append(
                    f"| `{f.name}` | {_cell(typ)} | {default} | {_cell(fdocs.get(f.name, ''))} |"
                )
            out += [
                "",
                "**Fields**",
                "",
                "| Field | Type | Default | Description |",
                "|---|---|---|---|",
                *rows,
            ]
        methods = [
            (n, m)
            for n, m in vars(obj).items()
            if not n.startswith("_") and inspect.isfunction(m) and inspect.getdoc(m)
        ]
        for n, m in methods:
            out += [
                "",
                f"#### {name}.{n}",
                "",
                "```python",
                _signature(n, m),
                "```",
                "",
                render_docstring(inspect.getdoc(m)),
            ]
    elif callable(obj):
        out += [f"### {name}", "", "```python", _signature(name, obj), "```", ""]
        out.append(render_docstring(inspect.getdoc(obj) or "", _annotations(obj)))
    else:
        out += [f"### {name}", "", "```python", f"{name} = {obj!r}", "```"]
    return "\n".join(out).strip()


def render_module(module_name: str, title: str, position: int) -> str:
    mod = importlib.import_module(module_name)
    names = list(getattr(mod, "__all__", []))
    out = [
        "---",
        f"title: {title}",
        f"sidebar_label: {title}",
        f"sidebar_position: {position}",
        "---",
        "",
        "<!-- Generated by scripts/gen_api.py from the docstrings. Do not edit. -->",
        "",
        f"`{module_name}`",
        "",
    ]
    doc = inspect.getdoc(mod)
    if doc:
        out += [prose(doc, heading_level=3), ""]
    if names:
        out += ["## Contents", ""]
        out += [f"- [`{n}`](#{n.lower()})" for n in names]
        out.append("")
    for n in names:
        out += [render_object(n, getattr(mod, n)), ""]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).rstrip("\n") + "\n"


def generate(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    INDEX.clear()
    for module_name, _ in MODULES:
        mod = importlib.import_module(module_name)
        for n in getattr(mod, "__all__", []):
            INDEX.setdefault(n, (slug(module_name), n.lower()))
    (out_dir / "_category_.json").write_text(
        '{\n  "label": "API reference",\n  "position": 10\n}\n', encoding="utf-8"
    )
    written = []
    for position, (module_name, title) in enumerate(MODULES, start=1):
        path = out_dir / f"{slug(module_name)}.md"
        path.write_text(render_module(module_name, title, position), encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    out = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parents[1] / "docs" / "api"
    )
    for p in generate(out):
        print("wrote", p)
