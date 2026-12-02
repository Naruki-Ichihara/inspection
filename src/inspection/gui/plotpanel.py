"""A matplotlib figure in the papers' style, with its toolbar and a print-ready export."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import QFileDialog, QInputDialog, QVBoxLayout, QWidget

from inspection.gui import figstyle as fs

__all__ = ["EXPORT_SIZES", "PlotPanel"]

EXPORT_SIZES = {
    "As drawn in the papers (7 x 5.8 in)": None,
    "Single column, print sizes (90 mm)": fs.WIDTHS["single"],
    "Double column, print sizes (190 mm)": fs.WIDTHS["double"],
}


class PlotPanel(QWidget):
    """Draws with ``render(fig)``; :meth:`redraw` on screen, :meth:`save_figure` to a file.

    ``render`` builds the whole figure (axes included) and is called again for the export,
    so the saved figure is drawn fresh at the chosen size.
    """

    def __init__(self, render: Callable[[Figure], None], parent: QWidget | None = None):
        super().__init__(parent)
        self.render = render
        with matplotlib.rc_context(fs.RC):
            self.figure = Figure(figsize=fs.SIZE, dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.canvas, 1)

    def redraw(self) -> None:
        self.figure.clear()
        with matplotlib.rc_context(fs.RC):
            self.render(self.figure)
        self.canvas.draw_idle()

    def save_figure(self, name: str = "figure") -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save figure",
            str(Path.home() / f"{name}.png"),
            "PNG (*.png);;EPS (*.eps);;PDF (*.pdf);;SVG (*.svg)",
        )
        if not path:
            return
        choice, ok = QInputDialog.getItem(self, "Save figure", "Size", list(EXPORT_SIZES), 0, False)
        if not ok:
            return
        with matplotlib.rc_context(fs.RC):
            fig = Figure(figsize=fs.SIZE, layout="constrained")
            self.render(fig)
            if EXPORT_SIZES[choice] is not None:
                fs.to_print(fig, EXPORT_SIZES[choice])
            fs.save(fig, path)
