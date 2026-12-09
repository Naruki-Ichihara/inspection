"""Light or dark widgets: Qt's colour scheme, under the Fusion style.

``"dark"`` (the default) and ``"light"`` force one, ``"system"`` follows the operating
system's setting.
The slice views are dark in both; the plots keep the papers' white figure style, as they
are exported.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication

__all__ = ["THEMES", "apply_theme"]

THEMES = {"system": "&System", "light": "&Light", "dark": "&Dark"}
"""The themes, and their labels in View → Theme."""


def apply_theme(name: str) -> None:
    """Switch the running application to the theme ``name`` (a key of :data:`THEMES`)."""
    hints = QGuiApplication.styleHints()
    if name == "dark":
        hints.setColorScheme(Qt.ColorScheme.Dark)
    elif name == "light":
        hints.setColorScheme(Qt.ColorScheme.Light)
    else:
        hints.unsetColorScheme()
