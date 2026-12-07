"""The optional plugins the viewer can use, and whether each is installed.

The Windows installer lets the user leave plugins out; a plugin left out has no menu, and
results only it can make or edit cannot be edited (results it alone can read are left out
when a scene opens, with a note). From a Python install, every plugin whose modules import
is available.

========== ===================== ==========================================================
key        name                  needs
========== ===================== ==========================================================
composites Composites            :mod:`inspection.plugin.composites`
insegt     InSegt                :mod:`inspection.plugin.insegt`
ud_fibres  UD fibre tracking     :mod:`inspection.plugin.ud_fiber_track`
mesh       FE mesh               UD fibre tracking and gmsh
========== ===================== ==========================================================
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from functools import cache

__all__ = ["PLUGINS", "Plugin", "PluginMissing", "available", "tool_available"]


@dataclass(frozen=True)
class Plugin:
    name: str
    modules: tuple[str, ...]
    """Modules that must be importable."""


PLUGINS = {
    "composites": Plugin("Composites", ("inspection.plugin.composites",)),
    "insegt": Plugin("InSegt", ("inspection.plugin.insegt",)),
    "ud_fibres": Plugin("UD fibre tracking", ("inspection.plugin.ud_fiber_track",)),
    "mesh": Plugin("FE mesh", ("inspection.plugin.ud_fiber_track", "gmsh")),
}

_TOOLS = {"insegt": "insegt", "ud_fibres": "ud_fibres", "reconstruct": "ud_fibres", "mesh": "mesh"}
"""The plugin each tool of :data:`inspection.gui.runs.TOOLS` needs (others: none)."""


class PluginMissing(ValueError):
    """Something needs a plugin that is not installed."""

    def __init__(self, key: str, what: str):
        self.key = key
        super().__init__(f"{what} needs the {PLUGINS[key].name} plugin, which is not installed")


@cache
def available(key: str) -> bool:
    """Whether plugin ``key`` is installed."""
    for module in PLUGINS[key].modules:
        try:
            if importlib.util.find_spec(module) is None:
                return False
        except ImportError:  # a parent package missing
            return False
    return True


def tool_available(tool: str | None) -> bool:
    """Whether the tool that made a result (a key of ``runs.TOOLS``) can run here."""
    return tool is not None and (tool not in _TOOLS or available(_TOOLS[tool]))
