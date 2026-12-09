"""Graphical viewer (optional; ``pip install inspection[gui]``).

The core package never imports this one. Only :mod:`inspection.gui.state` works without
Qt; the widgets need PySide6, pyvista and pyvistaqt.

Examples
--------
Open the viewer from a script on a volume already in memory::

    from inspection.io import read_volume
    from inspection.gui import view

    view(read_volume("scan.tif"), spacing=(0.005, 0.005, 0.005))
"""

from __future__ import annotations

import os
import sys

import numpy as np

# pyvistaqt goes through qtpy, which must pick PySide6 even if another binding is installed
os.environ.setdefault("QT_API", "pyside6")

__all__ = ["main", "view"]


def _application():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    created = app is None
    if created:
        app = QApplication(sys.argv[:1])
        app.setApplicationName("inspection")
        app.setStyle("Fusion")
        from PySide6.QtGui import QFont

        from inspection.gui.fonts import FAMILY

        font = QFont(app.font())
        font.setFamilies([FAMILY, "Liberation Sans", "Arimo", "Helvetica"])
        app.setFont(font)
    return app, created


def main() -> int:
    """Start the viewer with an empty window, maximised (the ``inspection-gui``
    command), a card with the logo, version and copyright shown while it loads."""
    app, _ = _application()
    from inspection.gui.settings import AppSettings
    from inspection.gui.splash import show_splash
    from inspection.gui.theme import apply_theme

    apply_theme(AppSettings.load().theme)

    splash = show_splash()  # before the heavy imports below
    from inspection.gui.main_window import MainWindow, icon

    app.setWindowIcon(icon())
    window = MainWindow()
    window.showMaximized()  # the whole screen, title bar and taskbar kept
    splash.finish(window)
    return app.exec()


def view(volume: np.ndarray, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)):
    """Open the viewer on a volume ``(z, y, x)``.

    Blocks until the window is closed, unless a Qt application is already running (e.g.
    IPython with ``%gui qt``); then the window is returned at once.

    Parameters
    ----------
    volume
        Grayscale volume ``(z, y, x)``.
    spacing
        Voxel size in ``(z, y, x)`` order.
    """
    from inspection.gui.main_window import MainWindow, icon

    app, created = _application()
    app.setWindowIcon(icon())
    window = MainWindow()
    window.set_volume(volume, spacing)
    window.show()
    if created:
        app.exec()
    return window
