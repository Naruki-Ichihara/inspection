import ast
import pathlib

import inspection.plugin

SRC = pathlib.Path(inspection.__file__).parent


def test_plugin_imports():
    assert inspection.plugin.__all__ == []


def test_core_does_not_import_plugin():
    """The core package must stay usable without the plugin dependencies."""
    for path in SRC.rglob("*.py"):
        if "plugin" in path.relative_to(SRC).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [("." * node.level) + (node.module or "")]
            for n in names:
                assert "plugin" not in n.split("."), f"{path}: imports {n}"
