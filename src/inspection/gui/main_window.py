"""Main window: the view in the centre, the display panel on the right."""

from __future__ import annotations

import gc
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QAction, QActionGroup, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QDockWidget,
    QGridLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QTabWidget,
    QWidget,
)

import inspection
from inspection.gui.axes_dialog import AxesDialog
from inspection.gui.composites_window import CompositesWindow
from inspection.gui.data_window import DataWindow
from inspection.gui.import_dialog import ImportDialog, ImportSettings, available_memory
from inspection.gui.orientation_dialog import OrientationDialog
from inspection.gui.panels.display import DisplayPanel
from inspection.gui.panels.results import ResultsPanel
from inspection.gui.panels.roi import RoiPanel
from inspection.gui.results import MapImage
from inspection.gui.roi_overlay import lines_2d, lines_3d
from inspection.gui.settings import AppSettings, SettingsDialog
from inspection.gui.state import ViewerState, auto_window
from inspection.gui.view2d import SliceView
from inspection.gui.view3d import Viewer3D
from inspection.gui.worker import ReadWorker, start_read
from inspection.roi import Box, Cylinder, Prism, in_plane_axes

__all__ = ["MainWindow", "icon"]

_RESOURCES = Path(__file__).resolve().parent / "resources"


@dataclass
class _Reading:
    """A read in progress, kept alive until it ends."""

    thread: QThread
    worker: ReadWorker
    progress: QProgressDialog
    settings: ImportSettings
    window: tuple[float, float]


def icon() -> QIcon:
    return QIcon(str(_RESOURCES / "icon.svg"))


class MainWindow(QMainWindow):
    """The viewer window: 3D alone, or four panes (the z, y and x slices in 2D, and 3D)."""

    volumeChanged = Signal()
    """A volume was shown or released."""

    def __init__(self, parent: QWidget | None = None, off_screen=None):
        super().__init__(parent)
        self._off_screen = off_screen
        self.source: ImportSettings | None = None
        """How the volume shown was read; ``None`` for a volume passed in memory."""
        self._reading: _Reading | None = None
        self.data_window: DataWindow | None = None
        self.composites_window: CompositesWindow | None = None
        self.settings = AppSettings.load()
        self.setWindowTitle("inspection")
        self.setWindowIcon(icon())
        self.resize(1280, 800)

        self.state = ViewerState()
        central = QWidget(self)
        self.view3d = Viewer3D(self.state, parent=central, off_screen=off_screen)
        self.views2d = [
            SliceView(self.state, axis, self.view3d.property, parent=central, off_screen=off_screen)
            for axis in range(3)
        ]
        grid = QGridLayout(central)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(2)
        grid.addWidget(self.views2d[0], 0, 0)  # z slice: the image as in the file
        grid.addWidget(self.view3d, 0, 1)
        grid.addWidget(self.views2d[1], 1, 0)
        grid.addWidget(self.views2d[2], 1, 1)
        self.setCentralWidget(central)

        self.panel = DisplayPanel(self.state)
        self.panel.windowChanged.connect(self._window_changed)
        self.panel.sliceChanged.connect(self._slice_changed)
        for view in self.views2d:
            # through the panel, so its slider, the state and every view follow
            view.sliceRequested.connect(lambda axis, i: self.panel.sliders[axis].setValue(i))
        self.panel.visibilityChanged.connect(self.view3d.update_visibility)
        self.panel.autoWindowRequested.connect(self._auto_window)
        dock = QDockWidget("Display", self)
        dock.setObjectName("display")
        dock.setWidget(self.panel)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        dock.setMinimumWidth(300)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

        # regions of interest, in a tab next to Display
        self.roi_panel = RoiPanel(self.state)
        self.roi_panel.roisChanged.connect(self._refresh_rois)
        self.roi_panel.drawToggled.connect(self._draw_toggled)
        for view in self.views2d:
            view.drawEvent.connect(self._on_draw)
        self.roi_dock = QDockWidget("ROI", self)
        self.roi_dock.setObjectName("roi")
        self.roi_dock.setWidget(self.roi_panel)
        self.roi_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.roi_dock)
        self.tabifyDockWidget(dock, self.roi_dock)

        # analysis results, a third tab
        self.results_panel = ResultsPanel(self.state)
        self.results_panel.displayChanged.connect(self._refresh_results)
        self.results_dock = QDockWidget("Results", self)
        self.results_dock.setObjectName("results")
        self.results_dock.setWidget(self.results_panel)
        self.results_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.results_dock)
        self.tabifyDockWidget(self.roi_dock, self.results_dock)
        self.setTabPosition(Qt.DockWidgetArea.RightDockWidgetArea, QTabWidget.TabPosition.North)
        for d in (dock, self.roi_dock, self.results_dock):
            d.setTitleBarWidget(QWidget())  # the tabs already name the panels
        dock.raise_()
        self._anchor: tuple[float, float, float] | None = None
        self._open_polygon: int | None = None  # index of a polygon still being clicked

        self.info = QLabel()
        self.statusBar().addPermanentWidget(self.info)
        self._build_menus()
        self.set_layout(self.settings.layout)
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

        edit_menu = self.menuBar().addMenu("&Edit")
        axes = QAction("&Axes...", self)
        axes.setShortcut("Ctrl+T")
        axes.setStatusTip("Swap and flip the axes of the volume")
        axes.triggered.connect(self.edit_axes)
        edit_menu.addAction(axes)
        edit_menu.addSeparator()
        settings = QAction("&Settings...", self)
        settings.setShortcut("Ctrl+,")
        settings.triggered.connect(self.edit_settings)
        edit_menu.addAction(settings)

        analysis_menu = self.menuBar().addMenu("&Analysis")
        roi = QAction("&Regions of interest", self)
        roi.setShortcut("Ctrl+R")
        roi.triggered.connect(self.show_rois)
        analysis_menu.addAction(roi)
        analysis_menu.addSeparator()
        orientation = QAction("&Orientation...", self)
        orientation.setShortcut("Ctrl+Shift+O")
        orientation.setStatusTip("Fibre orientation from the structure tensor, in a region")
        orientation.triggered.connect(self.run_orientation)
        analysis_menu.addAction(orientation)
        composites = QAction("&Composites...", self)
        composites.setShortcut("Ctrl+Shift+C")
        composites.setStatusTip("Materials, elastic properties and compressive strength")
        composites.triggered.connect(self.show_composites)
        analysis_menu.addAction(composites)

        data_menu = self.menuBar().addMenu("&Data")
        histograms = QAction("&Histograms...", self)
        histograms.setShortcut("Ctrl+H")
        histograms.setStatusTip("Distributions of the orientation results, in their own window")
        histograms.triggered.connect(self.show_data)
        data_menu.addAction(histograms)

        view_menu = self.menuBar().addMenu("&View")
        group = QActionGroup(self)
        self.layout_actions = {}
        for key, label, shortcut in (("3d", "&3D", "Ctrl+1"), ("four", "&Four panes", "Ctrl+4")):
            action = QAction(label, self, checkable=True)
            action.setShortcut(shortcut)
            action.triggered.connect(lambda _=False, k=key: self.set_layout(k))
            group.addAction(action)
            view_menu.addAction(action)
            self.layout_actions[key] = action
        view_menu.addSeparator()
        reset = QAction("&Reset cameras", self)
        reset.setShortcut("R")
        reset.triggered.connect(self.reset_cameras)
        view_menu.addAction(reset)

        help_menu = self.menuBar().addMenu("&Help")
        about = QAction("&About inspection", self)
        about.triggered.connect(self._about)
        help_menu.addAction(about)

    # --- layout -----------------------------------------------------------------------

    def set_layout(self, key: str) -> None:
        """``"3d"``: the 3D view alone; ``"four"``: the three slices in 2D and 3D."""
        if key not in ("3d", "four"):
            key = "3d"
        for view in self.views2d:
            view.setVisible(key == "four")
        self.layout_actions[key].setChecked(True)
        if self.settings.layout != key:
            self.settings = replace(self.settings, layout=key)
            self.settings.save()
        if key == "four" and self.state.volume is not None:
            for view in self.views2d:
                view.reset_camera()

    def reset_cameras(self) -> None:
        self.view3d.reset_camera()
        for view in self.views2d:
            view.reset_camera()

    def _window_changed(self) -> None:
        self.view3d.update_window()  # the image property is shared with the 2D views
        for view in self.views2d:
            view.render()

    def _slice_changed(self, axis: int) -> None:
        self.view3d.update_slice(axis)
        for view in self.views2d:
            view.update_slices()
        self._refresh_rois(only_2d=True)

    # --- regions of interest ----------------------------------------------------------

    def run_orientation(self) -> None:
        """Analysis → Orientation: options, run, then the result joins the Results panel."""
        if self.state.volume is None:
            return
        dialog = OrientationDialog(self.state, self)
        accepted = dialog.exec() == OrientationDialog.DialogCode.Accepted
        layer = dialog.layer
        dialog.deleteLater()
        if not accepted or layer is None:
            return
        roi_names = [r.name for r in self.state.rois]
        if layer.region in roi_names:
            layer.color = self.state.roi_colors[roi_names.index(layer.region)]
        self.state.results.append(layer)
        self.results_panel.sync(select=len(self.state.results) - 1)
        self.results_dock.show()
        self.results_dock.raise_()
        self._refresh_results()

    def _refresh_results(self) -> None:
        """Layer the shown results' maps over the slices of every view."""
        s = self.state
        images = []
        if s.volume is not None:
            images = [MapImage(r, s.spacing) for r in s.results if r.shown]
        self._map_images = images  # keep the shared memory alive while drawn
        self.view3d.set_overlays(images)
        for view in self.views2d:
            view.set_overlays(images)
        if self.data_window is not None:
            self.data_window.refresh_results()
        if self.composites_window is not None:
            self.composites_window.refresh_results()

    def show_composites(self) -> None:
        """Analysis → Composites: the composites plugin, in its own window."""
        if self.composites_window is None:
            self.composites_window = CompositesWindow(self.state, self)
            frame = self.frameGeometry()
            self.composites_window.move(frame.left() + 40, frame.top() + 40)
        self.composites_window.refresh_results()
        self.composites_window.show()
        self.composites_window.raise_()
        self.composites_window.activateWindow()

    def show_data(self) -> None:
        """Data → Histograms: the plot window, beside this one."""
        if self.data_window is None:
            self.data_window = DataWindow(self.state, self)
            frame = self.frameGeometry()
            self.data_window.move(frame.right() + 8, frame.top())
        self.data_window.refresh_results()
        self.data_window.show()
        self.data_window.raise_()
        self.data_window.activateWindow()

    def show_rois(self) -> None:
        """Analysis → Regions of interest: bring the ROI panel to the front."""
        self.roi_dock.show()
        self.roi_dock.raise_()

    def _refresh_rois(self, only_2d: bool = False) -> None:
        """Redraw the outlines of the visible regions in every view."""
        s = self.state
        if s.volume is None:
            outlines3d, per_view = [], {v.axis: [] for v in self.views2d}
        else:
            outlines3d, per_view = [], {v.axis: [] for v in self.views2d}
            for i, (roi, shown) in enumerate(zip(s.rois, s.roi_visible, strict=True)):
                if not shown:
                    continue
                colour = s.roi_colors[i]
                width = 3.0 if i == s.selected_roi else 1.5
                closed = i != self._open_polygon
                if not only_2d:
                    outlines3d.append(
                        (lines_3d(roi, s.shape, s.spacing, closed=closed), colour, width)
                    )
                for view in self.views2d:
                    lines = lines_2d(
                        roi, s.shape, s.spacing, view.axis, s.slices[view.axis], closed=closed
                    )
                    per_view[view.axis].append((lines, colour, width))
        if not only_2d:
            self.view3d.set_rois(outlines3d)
        for view in self.views2d:
            view.set_rois(per_view[view.axis])

    def _draw_toggled(self, on: bool) -> None:
        if on and self.settings.layout != "four":
            self.set_layout("four")  # drawing happens in the 2D views
        for view in self.views2d:
            view.drawing = on
        if not on and self._open_polygon is not None:
            self._open_polygon = None
            self._refresh_rois()

    def _on_draw(self, view_axis: int, kind: str, z: float, y: float, x: float) -> None:
        """Left-button events from a 2D view while drawing the selected region."""
        s = self.state
        i = s.selected_roi
        if i is None or s.volume is None:
            return
        roi, p, shape = s.rois[i], (z, y, x), s.shape
        if kind == "press":
            self._anchor = p
        anchor = self._anchor or p

        def span(axis: int) -> tuple[int, int]:
            lo, hi = sorted((anchor[axis], p[axis]))
            lo = int(np.clip(np.floor(lo), 0, shape[axis] - 1))
            hi = int(np.clip(np.ceil(hi), lo + 1, shape[axis]))
            return lo, hi

        new = None
        if isinstance(roi, Box):
            if kind in ("move", "release"):  # a click alone keeps the box
                ranges = list(roi.ranges)
                for axis in range(3):
                    if axis != view_axis:
                        ranges[axis] = span(axis)
                new = replace(roi, z=ranges[0], y=ranges[1], x=ranges[2])
        elif roi.axis != view_axis:  # cylinder or polygon seen from the side: its range
            if kind in ("move", "release"):
                new = replace(roi, range=span(roi.axis))
        elif isinstance(roi, Cylinder):
            ua, wa = in_plane_axes(roi.axis)
            if kind == "press":
                new = replace(roi, center=(p[ua], p[wa]), radius=0.0)
            elif kind in ("move", "release"):
                radius = float(np.hypot(p[ua] - roi.center[0], p[wa] - roi.center[1]))
                new = replace(roi, radius=radius)
        elif isinstance(roi, Prism):
            ua, wa = in_plane_axes(roi.axis)
            if kind == "press":
                start = self._open_polygon != i  # the first click starts a new outline
                self._open_polygon = i
                vertices = () if start else roi.vertices
                new = replace(roi, vertices=(*vertices, (p[ua], p[wa])))
            elif kind == "double":
                self._open_polygon = None
                new = roi
        if new is not None:
            self.roi_panel.set_roi(i, new)

    # --- volume -----------------------------------------------------------------------

    def set_volume(
        self, volume: np.ndarray, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> None:
        """Show a volume ``(z, y, x)`` with voxel size ``spacing`` in ``(z, y, x)`` order."""
        for view in self.views2d:  # let go of the old image before the 3D view empties it
            view.set_image(None)
        if self.state.shape != np.shape(volume):
            # regions are in voxels of the volume shown: they do not carry over
            self.state.clear_rois()
            self.state.clear_results()
            self._open_polygon = None
        self.state.set_volume(volume, spacing)
        self.panel.sync()
        self.roi_panel.sync()
        self.results_panel.sync()
        self.view3d.reload()
        for view in self.views2d:
            view.set_image(self.view3d.image)
        self._refresh_rois()
        self._refresh_results()
        self._show_info()
        self.volumeChanged.emit()

    def clear_volume(self) -> None:
        """Drop the volume shown, freeing its memory."""
        for view in self.views2d:
            view.set_image(None)
        self.state.volume = None
        self.view3d.reload()
        self.panel.sync()
        self.roi_panel.sync()
        self._refresh_rois()
        self._refresh_results()
        self._show_info()
        gc.collect()
        self.volumeChanged.emit()

    def import_images(self) -> None:
        """File → Import images: the import dialog, then show what it read.

        The volume shown is released when reading starts, so that a large volume is never
        held twice.
        """
        dialog = ImportDialog(self, before_read=self.clear_volume)
        accepted = dialog.exec() == ImportDialog.DialogCode.Accepted
        volume, spacing, settings = dialog.volume, dialog.spacing, dialog.import_settings
        # the dialog is a child of this window: drop its reference to the volume and delete
        # it, or the volume would outlive clear_volume() and be held twice on the next read
        dialog.volume = None
        dialog.deleteLater()
        if accepted and volume is not None:
            self.source = settings
            self.set_volume(volume, spacing)

    def edit_settings(self) -> None:
        """Edit → Settings."""
        dialog = SettingsDialog(self.settings, self)
        if dialog.exec() == SettingsDialog.DialogCode.Accepted:
            self.settings = dialog.settings
        dialog.deleteLater()

    # --- axes -------------------------------------------------------------------------

    def edit_axes(self) -> None:
        """Edit → Axes: swap and flip axes, previewed at low resolution.

        A volume read from images is read again, one image at a time, straight into the
        new layout, so memory never holds two copies. A volume passed in memory has no
        images to read again and is transformed in memory (a second copy).
        """
        if self.state.volume is None:
            return
        if self.source is not None:
            note = "Applied by reading the source images again, one by one."
        else:
            note = "No source images: applied in memory, which needs a second copy."
        dialog = AxesDialog(
            self.state.volume,
            self.state.spacing,
            self.state.window,
            note,
            parent=self,
            off_screen=self._off_screen,
            preview_voxels=self.settings.preview_voxels,
        )
        accepted = dialog.exec() == AxesDialog.DialogCode.Accepted
        step, window = dialog.transform, self.state.window
        dialog.deleteLater()  # frees its preview copy and its VTK window
        if not accepted or step.is_identity:
            return
        # regions are in voxels of the current orientation: drop them, even when the
        # shape happens to stay the same
        self.state.clear_rois()
        self.state.clear_results()
        self._open_polygon = None
        self.roi_panel.sync()
        self.results_panel.sync()
        if self.source is not None:
            settings = replace(self.source, transform=self.source.transform.then(step))
            self._read_again(settings, window)
            return
        free = available_memory()
        if free is not None and self.state.volume.nbytes > 0.9 * free:
            QMessageBox.warning(self, "Axes", "Not enough memory for a second copy of the volume.")
            return
        volume = np.ascontiguousarray(step.apply(self.state.volume))
        spacing = step.spacing(self.state.spacing)
        self.clear_volume()
        self.set_volume(volume, spacing)
        self._restore_window(window)

    def _read_again(self, settings: ImportSettings, window: tuple[float, float]) -> None:
        self.clear_volume()
        total = settings.z[1] - settings.z[0]
        progress = QProgressDialog(
            "Reading the images in the new axis order...", "Stop", 0, total, self
        )
        progress.setWindowTitle("Axes")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        thread, worker = start_read(self, settings.read, settings.nbytes)
        # Slots must be methods of a QObject living in the GUI thread (this window or the
        # progress dialog): a plain function or lambda connected to the worker's signals
        # would run in the worker thread and touch widgets from there.
        worker.progressed.connect(self._read_progressed)
        worker.done.connect(self._read_done)
        worker.failed.connect(self._read_failed)
        worker.cancelled.connect(self._read_cancelled)
        progress.canceled.connect(self._read_stop)
        self._reading = _Reading(thread, worker, progress, settings, window)
        thread.start()

    def _read_progressed(self, done: int, total: int) -> None:
        if self._reading is not None:
            self._reading.progress.setValue(done)

    def _read_stop(self) -> None:
        if self._reading is not None:
            self._reading.worker.stop = True  # stops after the current image

    def _read_finish(self) -> _Reading:
        reading, self._reading = self._reading, None
        reading.thread.wait()
        reading.progress.close()
        reading.progress.deleteLater()
        return reading

    def _read_done(self, volume: np.ndarray) -> None:
        reading = self._read_finish()
        self.source = reading.settings
        self.set_volume(volume, reading.settings.volume_spacing)
        self._restore_window(reading.window)

    def _read_failed(self, message: str) -> None:
        self._read_finish()
        QMessageBox.critical(self, "Axes", message)

    def _read_cancelled(self) -> None:
        self._read_finish()
        self.statusBar().showMessage(
            "Stopped: the volume was released. Import it again with File → Import images.",
            15000,
        )

    def _restore_window(self, window: tuple[float, float]) -> None:
        self.state.window = window
        self.panel.sync()
        self._window_changed()

    def _auto_window(self) -> None:
        if self.state.volume is None:
            return
        self.state.window = auto_window(self.state.volume)
        self.panel.sync()
        self._window_changed()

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
        for view in self.views2d:
            view.close()
        self.view3d.close()
        super().closeEvent(event)
