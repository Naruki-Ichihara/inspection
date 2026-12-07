"""The viewer without its optional plugins (as when the installer leaves them out)."""

import subprocess
import sys

import pytest

pytest.importorskip("pyvistaqt")

from inspection.gui.plugins import PLUGINS, available, tool_available  # noqa: E402

_WITHOUT = r"""
import sys
from importlib.abc import MetaPathFinder

BLOCKED = {blocked!r}


class Block(MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if any(name == b or name.startswith(b + ".") for b in BLOCKED):
            raise ModuleNotFoundError(name)
        return None


sys.meta_path.insert(0, Block())

from PySide6.QtWidgets import QApplication

app = QApplication([])
from inspection.gui.main_window import MainWindow
from inspection.gui.plugins import available

w = MainWindow(off_screen=True)  # never shown
texts = set()
for menu in (w.analysis_menu, w.segmentation_menu):
    texts |= {{a.text() for a in menu.actions()}}
print(sorted(k for k in {plugins!r} if available(k)))
print(sorted(texts))
print(any(m.startswith("inspection.plugin.") for m in sys.modules))
w.close()
"""


def run_without(blocked):
    code = _WITHOUT.format(blocked=blocked, plugins=list(PLUGINS))
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=True
    ).stdout.splitlines()
    return eval(out[-3]), set(eval(out[-2])), out[-1] == "True"  # noqa: S307


def test_every_plugin_is_here_in_a_full_install():
    assert all(available(k) for k in PLUGINS)
    assert tool_available("otsu") and tool_available("mesh") and not tool_available(None)


def test_the_viewer_opens_without_any_plugin():
    plugins, menus, imported = run_without(
        [
            "inspection.plugin.composites",
            "inspection.plugin.insegt",
            "inspection.plugin.ud_fiber_track",
            "gmsh",
        ]
    )
    assert plugins == []
    assert "&Orientation..." in menus and "&Otsu..." in menus
    assert not {"&Composites...", "&InSegt...", "&UD fibre tracking"} & menus
    assert not imported  # nothing of the plugins was loaded


def test_fe_mesh_needs_gmsh():
    plugins, menus, _ = run_without(["gmsh"])
    assert plugins == ["composites", "insegt", "ud_fibres"]
    assert "&UD fibre tracking" in menus and "&InSegt..." in menus
