"""Main window: the view in the centre, the display panel on the right."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QDockWidget,
    QLabel,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QWidget,
)

import inspection
from inspection.gui.import_dialog import ImportDialog
from inspection.gui.panels.display import DisplayPanel
from inspection.gui.state import ViewerState, auto_window
from inspection.gui.view3d import Viewer3D

__all__ = ["MainWindow", "icon"]

_RESOURCES = Path(__file__).resolve().parent / "resources"


def icon() -> QIcon:
    return QIcon(str(_RESOURCES / "icon.svg"))


class MainWindow(QMainWindow):
    """The viewer window. Pages of the central stack are the view modes (3D for now)."""

    def __init__(self, parent: QWidget | None = None, off_screen=None):
        super().__init__(parent)
        self.setWindowTitle("inspection")
        self.setWindowIcon(icon())
        self.resize(1280, 800)

        self.state = ViewerState()
        self.view3d = Viewer3D(self.state, off_screen=off_screen)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.view3d)
        self.setCentralWidget(self.stack)

        self.panel = DisplayPanel(self.state)
        self.panel.windowChanged.connect(self.view3d.update_window)
        self.panel.sliceChanged.connect(self.view3d.update_slice)
        self.panel.visibilityChanged.connect(self.view3d.update_visibility)
        self.panel.autoWindowRequested.connect(self._auto_window)
        dock = QDockWidget("Display", self)
        dock.setObjectName("display")
        dock.setWidget(self.panel)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        dock.setMinimumWidth(300)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

        self.info = QLabel()
        self.statusBar().addPermanentWidget(self.info)
        self._build_menus()
        self._show_info()

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        import_action = QAction("&Import images...", self)
        import_action.setShortcut("Ctrl+I")
        import_action.triggered.connect(self.import_images)
        file_menu.addAction(import_action)
        file_menu.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        view_menu = self.menuBar().addMenu("&View")
        reset = QAction("&Reset camera", self)
        reset.setShortcut("R")
        reset.triggered.connect(self.view3d.reset_camera)
        view_menu.addAction(reset)

        help_menu = self.menuBar().addMenu("&Help")
        about = QAction("&About inspection", self)
        about.triggered.connect(self._about)
        help_menu.addAction(about)

    # --- volume -----------------------------------------------------------------------

    def set_volume(
        self, volume: np.ndarray, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> None:
        """Show a volume ``(z, y, x)`` with voxel size ``spacing`` in ``(z, y, x)`` order."""
        self.state.set_volume(volume, spacing)
        self.panel.sync()
        self.view3d.reload()
        self._show_info()

    def clear_volume(self) -> None:
        """Drop the volume shown, freeing its memory."""
        self.state.volume = None
        self.view3d.reload()
        self.panel.sync()
        self._show_info()
        gc.collect()

    def import_images(self) -> None:
        """File → Import images: the import dialog, then show what it read.

        The volume shown is released when reading starts, so that a large volume is never
        held twice.
        """
        dialog = ImportDialog(self, before_read=self.clear_volume)
        if dialog.exec() == ImportDialog.DialogCode.Accepted and dialog.volume is not None:
            self.set_volume(dialog.volume, dialog.spacing)

    def _auto_window(self) -> None:
        if self.state.volume is None:
            return
        self.state.window = auto_window(self.state.volume)
        self.panel.sync()
        self.view3d.update_window()

    def _show_info(self) -> None:
        s = self.state
        if s.volume is None:
            self.info.setText("No volume")
            return
        nz, ny, nx = s.shape
        sz, sy, sx = s.spacing
        self.info.setText(
            f"{nx} × {ny} × {nz} (x × y × z)   {s.volume.dtype}   "
            f"voxel {sx:g} × {sy:g} × {sz:g}"
        )

    def _about(self) -> None:
        QMessageBox.about(
            self,
            "About inspection",
            f"<b>inspection</b> {inspection.__version__}<br>"
            "Inspection tools for X-ray CT volumes of fibre-reinforced composites.<br>"
            '<a href="https://naruki-ichihara.github.io/inspection/">Documentation</a>',
        )

    def closeEvent(self, event) -> None:
        self.view3d.close()
        super().closeEvent(event)
