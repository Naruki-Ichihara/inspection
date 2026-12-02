"""One sans-serif font (Arial, or a metric-compatible substitute) for the whole viewer.

VTK draws text with its own built-in faces unless it is given a font file, so the views
load the system's Arial file; Qt widgets use the same family by name.
"""

from __future__ import annotations

import os
import sys
from functools import cache
from pathlib import Path

__all__ = ["FAMILY", "font_file", "use_font"]

FAMILY = "Arial"

# Arial, then fonts with the same metrics where Arial is not installed
_CANDIDATES = (
    "arial.ttf",
    "Arial.ttf",
    "LiberationSans-Regular.ttf",
    "Arimo-Regular.ttf",
    "DejaVuSans.ttf",
)


def _font_dirs() -> list[Path]:
    if sys.platform == "win32":
        windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
        local = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts"
        return [windir / "Fonts", local]
    if sys.platform == "darwin":
        return [Path("/System/Library/Fonts/Supplemental"), Path("/Library/Fonts")]
    return [Path("/usr/share/fonts"), Path.home() / ".local/share/fonts"]


@cache
def font_file() -> str | None:
    """Path of the Arial (or substitute) TrueType file, or ``None`` if none is found."""
    for name in _CANDIDATES:
        for folder in _font_dirs():
            direct = folder / name
            if direct.is_file():
                return str(direct)
            if folder.is_dir() and sys.platform not in ("win32", "darwin"):
                found = next(folder.rglob(name), None)
                if found is not None:
                    return str(found)
    return None


def use_font(text_property) -> None:
    """Make a ``vtkTextProperty`` draw with :func:`font_file` (no change if none)."""
    path = font_file()
    if path is None:
        return
    from vtkmodules.vtkRenderingCore import vtkTextProperty

    text_property.SetFontFamily(vtkTextProperty.GetFontFamilyFromString("File"))
    text_property.SetFontFile(path)
