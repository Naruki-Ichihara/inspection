"""Main window: the view in the centre, the display panel on the right."""

from __future__ import annotations

import gc
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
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
from inspection.gui.data_window import DataWindow
from inspection.gui.export import ExportDialog
from inspection.gui.import_dialog import ImportDialog, ImportSettings, available_memory
from inspection.gui.mesh_overlay import mesh_actor, overlay
from inspection.gui.orientation_dialog import OrientationDialog
from inspection.gui.otsu_window import OtsuWindow
from inspection.gui.panels.display import DisplayPanel
from inspection.gui.panels.results import ResultsPanel
from inspection.gui.panels.roi import RoiPanel, roi_color
from inspection.gui.plugins import available, tool_available
from inspection.gui.region_window import same_shape
from inspection.gui.result_io import load_result, save_result
from inspection.gui.results import MapImage, MeshLayer, ObjectLayer, line_polydata
from inspection.gui.roi_overlay import lines_2d, lines_3d
from inspection.gui.runs import TOOLS, new_run, place, tool_of
from inspection.gui.scene_io import SUFFIX as SCENE_SUFFIX
from inspection.gui.scene_io import load_scene, save_scene, scene_volume_nbytes
from inspection.gui.settings import AppSettings, SettingsDialog
from inspection.gui.state import ViewerState, auto_window
from inspection.gui.theme import THEMES, apply_theme
from inspection.gui.view2d import SliceView
from inspection.gui.view3d import Viewer3D
from inspection.gui.worker import ReadWorker, start_read
from inspection.roi import Box, Cylinder, Prism, Roi, in_plane_axes, load_rois, save_rois

if TYPE_CHECKING:  # plugin windows: imported when first opened, if installed
    from inspection.gui.composites_window import CompositesWindow
    from inspection.gui.insegt_window import InSegtWindow
    from inspection.gui.mesh_window import MeshWindow
    from inspection.gui.reconstruct_window import ReconstructWindow
    from inspection.gui.ud_fiber_window import UdFiberWindow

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
        self.insegt_window: InSegtWindow | None = None
        self.otsu_window: OtsuWindow | None = None
        self.ud_fiber_window: UdFiberWindow | None = None
        self.reconstruct_window: ReconstructWindow | None = None
        self.mesh_window: MeshWindow | None = None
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
        self.panel.visibilityChanged.connect(self._draw_meshes)
        self._mesh_timer = QTimer(self)  # meshes follow a moving slice, not every step
        self._mesh_timer.setSingleShot(True)
        self._mesh_timer.setInterval(40)
        self._mesh_timer.timeout.connect(self._draw_meshes)
        self._cutaway_sides: list[int] | None = None  # as last drawn
        self.view3d.cameraMoved.connect(self._camera_moved)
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
        self.results_panel.exportRequested.connect(lambda: self.export_result())
        self.results_panel.editRequested.connect(self.edit_result)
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
        import_scene = QAction("Import &scene...", self)
        import_scene.setShortcut("Ctrl+O")
        import_scene.setStatusTip(
            "A whole session saved with Export → Scene: volume, regions, results (.inscene)"
        )
        import_scene.triggered.connect(lambda: self.import_scene())
        file_menu.addAction(import_scene)
        import_results = QAction("Import &results...", self)
        import_results.setStatusTip(
            "Results saved with Export → Selected result, or FE meshes saved with Save mesh "
            "(.npz)"
        )
        import_results.triggered.connect(lambda: self.import_results())
        file_menu.addAction(import_results)
        import_regions = QAction("Import re&gions...", self)
        import_regions.setStatusTip("Regions of interest saved with Export → Regions (.json)")
        import_regions.triggered.connect(lambda: self.import_regions())
        file_menu.addAction(import_regions)
        file_menu.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        export_menu = self.export_menu = self.menuBar().addMenu("E&xport")
        slices = QAction("&Slices as TIFF...", self)
        slices.setShortcut("Ctrl+E")
        slices.setStatusTip("Slices of the volume as TIFF images, with the results shown")
        slices.triggered.connect(self.export_slices)
        export_menu.addAction(slices)
        export_menu.addSeparator()
        result = QAction("Selected &result...", self)
        result.setStatusTip("The result selected in the Results panel, to a file (.npz)")
        result.triggered.connect(lambda: self.export_result())
        export_menu.addAction(result)
        regions = QAction("Re&gions...", self)
        regions.setStatusTip("Every region of interest, to a file (.json)")
        regions.triggered.connect(lambda: self.export_regions())
        export_menu.addAction(regions)
        export_menu.addSeparator()
        scene = QAction("S&cene...", self)
        scene.setShortcut("Ctrl+S")
        scene.setStatusTip("The volume, its display, the regions and every result, in one file")
        scene.triggered.connect(lambda: self.export_scene())
        export_menu.addAction(scene)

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

        analysis_menu = self.analysis_menu = self.menuBar().addMenu("&Analysis")
        roi = QAction("&Regions of interest", self)
        roi.setShortcut("Ctrl+R")
        roi.triggered.connect(self.show_rois)
        analysis_menu.addAction(roi)
        analysis_menu.addSeparator()
        orientation = QAction("&Orientation...", self)
        orientation.setShortcut("Ctrl+Shift+O")
        orientation.setStatusTip("Fibre orientation from the structure tensor, in a region")
        orientation.triggered.connect(lambda: self.run_orientation())  # not `checked`
        analysis_menu.addAction(orientation)
        if available("composites"):
            composites = QAction("&Composites...", self)
            composites.setShortcut("Ctrl+Shift+C")
            composites.setStatusTip("Materials, elastic properties and compressive strength")
            composites.triggered.connect(self.show_composites)
            analysis_menu.addAction(composites)
        segmentation = self.segmentation_menu = analysis_menu.addMenu("&Segmentation")
        otsu = QAction("&Otsu...", self)
        otsu.setShortcut("Ctrl+Shift+B")
        otsu.setStatusTip("Otsu threshold of a region, touching objects split by watershed")
        otsu.triggered.connect(self.show_otsu)
        segmentation.addAction(otsu)
        if available("insegt"):
            insegt = QAction("&InSegt...", self)
            insegt.setShortcut("Ctrl+Shift+S")
            insegt.setStatusTip("Interactive segmentation of a region from a few annotated slices")
            insegt.triggered.connect(self.show_insegt)
            segmentation.addAction(insegt)
        if available("ud_fibres"):
            self._build_ud_menu(analysis_menu)
        self._build_other_menus()

    def _build_ud_menu(self, analysis_menu) -> None:
        ud_menu = self.ud_menu = analysis_menu.addMenu("&UD fibre tracking")
        ud = QAction("&Track...", self)
        ud.setShortcut("Ctrl+Shift+F")
        ud.setStatusTip(
            "Continuous fibres along z, tracked and mended from their cross-sections in one run"
        )
        ud.triggered.connect(self.show_ud_fibres)
        ud_menu.addAction(ud)
        rebuild = QAction("&Reconstruct binarized image...", self)
        rebuild.setShortcut("Ctrl+Shift+R")
        rebuild.setStatusTip("A clean 3D image of the fibres from their centre lines and diameter")
        rebuild.triggered.connect(self.show_reconstruct)
        ud_menu.addAction(rebuild)
        if available("mesh"):
            fe_mesh = QAction("Generate FE &mesh...", self)
            fe_mesh.setShortcut("Ctrl+Shift+E")
            fe_mesh.setStatusTip(
                "A tetrahedral mesh of fibres and matrix (shared nodes), for FEAX or ParaView"
            )
            fe_mesh.triggered.connect(self.show_mesh)
            ud_menu.addAction(fe_mesh)

    def _build_other_menus(self) -> None:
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
        theme_menu = view_menu.addMenu("&Theme")
        themes = QActionGroup(self)
        self.theme_actions = {}
        for key, label in THEMES.items():
            action = QAction(label, self, checkable=True)
            action.setChecked(key == self.settings.theme)
            action.triggered.connect(lambda _=False, k=key: self.set_theme(k))
            themes.addAction(action)
            theme_menu.addAction(action)
            self.theme_actions[key] = action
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

    def set_theme(self, name: str) -> None:
        """View → Theme: light, dark or the system's, kept for the next start."""
        apply_theme(name)
        self.theme_actions[name].setChecked(True)
        self.settings.theme = name
        self.settings.save()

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
        if any(isinstance(r, MeshLayer) and r.shown for r in self.state.results):
            self._mesh_timer.start()

    def _cutaway(self) -> tuple[list[float | None], list[int]]:
        """The planes of the slices shown, ``(x, y, z)``, and the side of each away from
        the camera (-1 low, +1 high): the corner on the camera's side is cut out."""
        s = self.state
        camera = self.view3d.camera_position()
        values, sides = [], []
        for xyz in range(3):
            axis = 2 - xyz  # coordinate (x, y, z) <- array axis (z, y, x)
            value = (s.slices[axis] + 0.5) * s.spacing[axis]
            values.append(value if s.visible[axis] else None)
            sides.append(-1 if camera[xyz] > value else 1)
        self._cutaway_sides = sides
        return values, sides

    def _camera_moved(self) -> None:
        """The view turned: redraw a cut-away mesh if the camera crossed a slice."""
        if not any(
            isinstance(r, MeshLayer) and r.shown and r.draw == "cutaway"
            for r in self.state.results
        ):
            return
        sides = self._cutaway_sides
        if sides != self._cutaway()[1] or sides is None:
            self._mesh_timer.start()

    def _draw_meshes(self) -> None:
        """Draw the shown FE meshes: cut by the slice in the 2D views; in 3D cut by the
        slices shown, their whole elements there, the outer surface, or cut away towards
        the viewer at the slices shown."""
        s = self.state
        shown = [r for r in s.results if isinstance(r, MeshLayer) and r.shown]
        if s.volume is None:
            shown = []
        in_3d, in_2d = [], {view.axis: [] for view in self.views2d}
        for r in shown:
            o = overlay(r)
            if r.draw == "surface":
                in_3d.append(mesh_actor(o.surface(), r.opacity, flat=False))
            if r.draw == "cutaway":
                values, sides = self._cutaway()
                in_3d.append(mesh_actor(o.cutaway(values, sides), r.opacity, flat=False))
            for axis in range(3):
                xyz = 2 - axis  # array axis (z, y, x) -> coordinate (x, y, z)
                value = (s.slices[axis] + 0.5) * s.spacing[axis]
                if r.draw in ("cut", "whole") and s.visible[axis]:
                    whole = r.draw == "whole"
                    data = o.whole(xyz, value) if whole else o.cut(xyz, value)
                    in_3d.append(mesh_actor(data, r.opacity, flat=not whole))
            for view in self.views2d:
                xyz = 2 - view.axis
                value = (s.slices[view.axis] + 0.5) * s.spacing[view.axis]
                data = o.cut(xyz, value, lift=view.mesh_lift())
                in_2d[view.axis].append(mesh_actor(data, r.opacity, flat=True))
        self.view3d.set_meshes(in_3d)
        for view in self.views2d:
            view.set_meshes(in_2d[view.axis])

    # --- regions of interest ----------------------------------------------------------

    def run_orientation(self, edit=None) -> None:
        """Analysis → Orientation: options, run, then the result joins the Results panel.
        With ``edit`` (an orientation result), its settings are restored and the result
        replaces it."""
        if self.state.volume is None:
            return
        dialog = OrientationDialog(self.state, self)
        if edit is not None:
            note = dialog.restore(edit)
            if note:
                QMessageBox.information(self, "Orientation", note)
        accepted = dialog.exec() == OrientationDialog.DialogCode.Accepted
        layer = dialog.layer
        dialog.deleteLater()
        if not accepted or layer is None:
            return
        roi_names = [r.name for r in self.state.rois]
        if layer.region in roi_names:
            layer.color = self.state.roi_colors[roi_names.index(layer.region)]
        run = None if edit is None else edit.params.get("run")
        if run is None or not any(r.params.get("run") == run for r in self.state.results):
            run = new_run()
        layer.params = {**layer.params, "tool": "orientation", "run": run, "part": 0, "parts": 1}
        self.add_result(layer)

    def edit_result(self, layer) -> None:
        """Results → Edit: open the tool that made ``layer`` with the settings of its run;
        running again replaces the run's results."""
        tool = tool_of(layer)
        if not tool_available(tool) or self.state.volume is None:
            return
        if layer.params.get("run") is None:  # an older result: a run of its own
            layer.params.update(tool=tool, run=new_run(), part=0, parts=1)
        if tool == "orientation":
            self.run_orientation(edit=layer)
            return
        window = {
            "otsu": self.otsu,
            "insegt": self.insegt,
            "ud_fibres": self.ud_fibres,
            "reconstruct": self.reconstruct,
            "mesh": self.mesh,
        }[tool]()
        self._bring_up(window)
        note = window.edit(layer)
        if note:
            QMessageBox.information(window, TOOLS[tool], note)

    def add_result(self, layer) -> None:
        """Add an analysis result to the Results panel and draw it; a result of a run made
        again replaces that run's (:func:`inspection.gui.runs.place`)."""
        row = place(self.state.results, layer)
        self.results_panel.sync(select=row)
        self.results_dock.show()
        self.results_dock.raise_()
        self._refresh_results()

    def _refresh_results(self) -> None:
        """Layer the shown results' maps over the slices of every view."""
        s = self.state
        images, lines = [], []
        if s.volume is not None:
            for r in s.results:
                if not r.shown:
                    continue
                if isinstance(r, MeshLayer):
                    continue  # drawn by _draw_meshes
                if isinstance(r, ObjectLayer) and r.draw == "lines" and r.lines is not None:
                    lines.append((line_polydata(r, s.spacing), r.opacity))
                else:
                    images.append(MapImage(r, s.spacing))
        self._map_images = images  # keep the shared memory alive while drawn
        self.view3d.set_overlays(images)
        self.view3d.set_lines(lines)
        for view in self.views2d:
            view.set_overlays(images)
        self._draw_meshes()
        if self.data_window is not None:
            self.data_window.refresh_results()
        if self.composites_window is not None:
            self.composites_window.refresh_results()
        if self.ud_fiber_window is not None:
            self.ud_fiber_window.refresh()
        if self.reconstruct_window is not None:
            self.reconstruct_window.refresh()
        if self.mesh_window is not None:
            self.mesh_window.refresh()

    def composites(self) -> CompositesWindow:
        """The composites window, created on first use (not shown)."""
        if self.composites_window is None:
            from inspection.gui.composites_window import CompositesWindow

            self.composites_window = CompositesWindow(self.state, self)
            frame = self.frameGeometry()
            self._place(self.composites_window, frame.left() + 40, frame.top() + 40)
        self.composites_window.refresh_results()
        return self.composites_window

    def show_composites(self) -> None:
        """Analysis → Composites: the composites plugin, in its own window."""
        self.composites()
        self.composites_window.show()
        self.composites_window.raise_()
        self.composites_window.activateWindow()

    def _region_window(self, attr: str, cls):
        """A segmentation window, created and connected on first use (not shown)."""
        window = getattr(self, attr)
        if window is None:
            window = cls(self.state, self)
            window.resultReady.connect(self.add_result)
            self.roi_panel.roisChanged.connect(window.refresh_rois)
            self.volumeChanged.connect(window.reset)
            frame = self.frameGeometry()
            self._place(window, frame.left() + 60, frame.top() + 60)
            setattr(self, attr, window)
        window.refresh_rois()
        return window

    def insegt(self) -> InSegtWindow:
        """The InSegt window (not shown)."""
        from inspection.gui.insegt_window import InSegtWindow

        return self._region_window("insegt_window", InSegtWindow)

    def otsu(self) -> OtsuWindow:
        """The Otsu window (not shown)."""
        return self._region_window("otsu_window", OtsuWindow)

    @staticmethod
    def _bring_up(window) -> None:
        window.show()
        window.raise_()
        window.activateWindow()

    def ud_fibres(self) -> UdFiberWindow:
        """The UD fibre tracking window, created and connected on first use (not shown)."""
        if self.ud_fiber_window is None:
            from inspection.gui.ud_fiber_window import UdFiberWindow

            self.ud_fiber_window = UdFiberWindow(self.state, self)
            self.ud_fiber_window.resultReady.connect(self.add_result)
            self.volumeChanged.connect(self.ud_fiber_window.reset)
            frame = self.frameGeometry()
            self._place(self.ud_fiber_window, frame.left() + 80, frame.top() + 80)
        self.ud_fiber_window.refresh()
        return self.ud_fiber_window

    def reconstruct(self) -> ReconstructWindow:
        """The reconstruction window, created and connected on first use (not shown)."""
        if self.reconstruct_window is None:
            from inspection.gui.reconstruct_window import ReconstructWindow

            self.reconstruct_window = ReconstructWindow(self.state, self)
            self.reconstruct_window.resultReady.connect(self.add_result)
            self.volumeChanged.connect(self.reconstruct_window.reset)
            frame = self.frameGeometry()
            self._place(self.reconstruct_window, frame.left() + 100, frame.top() + 100)
        self.reconstruct_window.refresh()
        return self.reconstruct_window

    def mesh(self) -> MeshWindow:
        """The FE mesh window, created and connected on first use (not shown)."""
        if self.mesh_window is None:
            from inspection.gui.mesh_window import MeshWindow

            self.mesh_window = MeshWindow(self.state, self)
            self.mesh_window.resultReady.connect(self.add_result)
            self.volumeChanged.connect(self.mesh_window.reset)
            frame = self.frameGeometry()
            self._place(self.mesh_window, frame.left() + 120, frame.top() + 120)
        self.mesh_window.refresh()
        return self.mesh_window

    def show_mesh(self) -> None:
        """Analysis → UD fibre tracking → Generate FE mesh, in its own window."""
        self._bring_up(self.mesh())

    def show_reconstruct(self) -> None:
        """Analysis → UD fibre tracking → Reconstruct binarized image, in its own window."""
        self._bring_up(self.reconstruct())

    def show_ud_fibres(self) -> None:
        """Analysis → UD fibre tracking → Track: continuous fibres along z, in their own window."""
        self._bring_up(self.ud_fibres())

    def show_insegt(self) -> None:
        """Analysis → Segmentation → InSegt: interactive segmentation, in its own window."""
        self._bring_up(self.insegt())

    def show_otsu(self) -> None:
        """Analysis → Segmentation → Otsu: threshold and watershed, in its own window."""
        self._bring_up(self.otsu())

    def data(self) -> DataWindow:
        """The histogram window, created on first use (not shown)."""
        if self.data_window is None:
            self.data_window = DataWindow(self.state, self)
            frame = self.frameGeometry()
            self._place(self.data_window, frame.right() + 8, frame.top())
        self.data_window.refresh_results()
        return self.data_window

    def show_data(self) -> None:
        """Data → Histograms: the plot window, beside this one."""
        self.data()
        self.data_window.show()
        self.data_window.raise_()
        self.data_window.activateWindow()

    def _place(self, window: QWidget, x: int, y: int) -> None:
        """Move ``window`` to ``(x, y)``, pulled back inside the screen of this window.

        Beside a maximised main window, or across the gap between two monitors, the
        wanted spot is off every screen and the window would open out of sight.
        """
        area = self.screen().availableGeometry()
        size = window.frameGeometry().size().expandedTo(window.sizeHint())
        x = max(area.left(), min(x, area.right() + 1 - size.width()))
        y = max(area.top(), min(y, area.bottom() + 1 - size.height()))
        window.move(x, y)

    def export_slices(self) -> None:
        """Export → Slices as TIFF."""
        if self.state.volume is None:
            QMessageBox.information(self, "Export", "Import a volume first.")
            return
        dialog = ExportDialog(self.state, self)
        if dialog.exec() == ExportDialog.DialogCode.Accepted and dialog.written:
            n = len(dialog.written)
            where = dialog.written[0] if n == 1 else dialog.written[0].parent
            self.statusBar().showMessage(
                f"Exported {n} file{'s' if n > 1 else ''} to {where}", 8000
            )
        dialog.deleteLater()

    # --- results and regions to and from files ------------------------------------------

    def export_result(self, path: str | None = None) -> None:
        """Export → Selected result: the result selected in the Results panel, as .npz."""
        layer = self.results_panel.current()
        if layer is None or self.state.volume is None:
            QMessageBox.information(self, "Export", "Select a result in the Results panel.")
            return
        if not path:
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in layer.name)
            path, _ = QFileDialog.getSaveFileName(
                self, "Export result", str(Path.home() / f"{safe.strip('_')}.npz"),
                "Result (*.npz)",
            )  # fmt: skip
        if not path:
            return
        roi = next((r for r in self.state.rois if r.name == layer.region), None)
        try:
            written = save_result(path, layer, self.state.shape, roi)
        except OSError as exc:
            QMessageBox.critical(self, "Export", f"Could not write: {exc}")
            return
        self.statusBar().showMessage(f"Exported {layer.name} to {written}", 8000)

    def import_results(self, paths: list[str] | None = None) -> None:
        """File → Import results: results saved as .npz, with their regions if missing."""
        if self.state.volume is None:
            QMessageBox.information(self, "Import", "Import the volume of the results first.")
            return
        if not paths:
            paths, _ = QFileDialog.getOpenFileNames(self, "Import results", "", "Result (*.npz)")
        failed = []
        for path in paths:
            try:
                layer, roi = load_result(path, self.state.shape)
            except (OSError, ValueError, KeyError) as exc:
                failed.append(f"{Path(path).name}: {exc}")
                continue
            if isinstance(layer, MeshLayer) and roi is None:  # a mesh saved with Save mesh
                problem = self._mesh_fits(layer)
                if problem:
                    failed.append(f"{Path(path).name}: {problem}")
                    continue
                roi = next(
                    (r for r in self.state.rois if r.bounds(self.state.shape) == layer.bounds),
                    None,
                )
                if roi is None:
                    z, y, x = ((b.start, b.stop) for b in layer.bounds)
                    roi = Box("Mesh", z=z, y=y, x=x)
                layer.region = self._adopt_region(roi)
                names = [r.name for r in self.state.rois]
                layer.color = self.state.roi_colors[names.index(layer.region)]
            elif roi is not None:
                layer.region = self._adopt_region(roi)
            self.add_result(layer)
        if failed:
            QMessageBox.warning(self, "Import", "\n".join(failed))

    def _mesh_fits(self, layer: MeshLayer) -> str:
        """Why a mesh saved on its own cannot go on the volume open, or ""."""
        spacing = layer.mesh.info.get("spacing")
        if spacing is None:
            return "the mesh does not say its voxel size"
        if not np.allclose(spacing, self.state.spacing, rtol=1e-6):
            sz, sy, sx = spacing
            vz, vy, vx = self.state.spacing
            return (
                f"the mesh was made with voxels of {sx:g} × {sy:g} × {sz:g}; the volume "
                f"open has {vx:g} × {vy:g} × {vz:g} (x × y × z)"
            )
        if any(
            b.start < 0 or b.stop > n for b, n in zip(layer.bounds, self.state.shape, strict=True)
        ):
            return "the mesh reaches beyond the volume open"
        return ""

    def _adopt_region(self, roi: Roi) -> str:
        """The name of the region equal in shape to ``roi``, adding ``roi`` if none is."""
        for r in self.state.rois:
            if same_shape(r, roi):
                return r.name
        names = {r.name for r in self.state.rois}
        name, k = roi.name, 2
        while name in names:
            name, k = f"{roi.name} ({k})", k + 1
        s = self.state
        s.rois.append(replace(roi, name=name))
        s.roi_visible.append(True)
        s.roi_colors.append(roi_color(len(s.rois) - 1))
        self.roi_panel.sync()
        self.roi_panel.roisChanged.emit()
        return name

    def export_regions(self, path: str | None = None) -> None:
        """Export → Regions: every region of interest, as JSON."""
        if not self.state.rois:
            QMessageBox.information(self, "Export", "There are no regions of interest.")
            return
        if not path:
            path, _ = QFileDialog.getSaveFileName(
                self, "Export regions", str(Path.home() / "regions.json"), "Regions (*.json)"
            )
        if not path:
            return
        try:
            save_rois(path, self.state.rois, self.state.shape)
        except OSError as exc:
            QMessageBox.critical(self, "Export", f"Could not write: {exc}")
            return
        self.statusBar().showMessage(f"Exported {len(self.state.rois)} regions to {path}", 8000)

    def import_regions(self, path: str | None = None) -> None:
        """File → Import regions: regions saved as JSON, added to those there are."""
        if self.state.volume is None:
            QMessageBox.information(self, "Import", "Import the volume of the regions first.")
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Import regions", "", "Regions (*.json)")
        if not path:
            return
        try:
            rois, shape = load_rois(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "Import", f"{Path(path).name}: {exc}")
            return
        if shape is not None and tuple(shape) != self.state.shape:
            QMessageBox.warning(
                self, "Import", "The regions were drawn on a volume of another size."
            )
            return
        for roi in rois:
            self._adopt_region(roi)

    def export_scene(self, path: str | None = None, compress: bool | None = None) -> None:
        """Export → Scene: the volume, display, regions and results in one file."""
        if self.state.volume is None:
            QMessageBox.information(self, "Export", "There is no volume to save.")
            return
        if not path:
            path, _ = QFileDialog.getSaveFileName(
                self, "Export scene", str(Path.home() / f"scene{SCENE_SUFFIX}"),
                f"Scene (*{SCENE_SUFFIX})",
            )  # fmt: skip
        if not path:
            return
        if compress is None:
            mb = self.state.volume.nbytes / 2**20
            answer = QMessageBox.question(
                self, "Export scene",
                f"Compress the volume ({mb:,.0f} MB)? Smaller, but slower to save and open.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )  # fmt: skip
            compress = answer == QMessageBox.StandardButton.Yes
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            written = save_scene(path, self.state, compress)
        except OSError as exc:
            QMessageBox.critical(self, "Export", f"Could not write: {exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        n = len(self.state.results)
        self.statusBar().showMessage(f"Saved the scene ({n} results) to {written}", 8000)

    def import_scene(self, path: str | None = None) -> None:
        """File → Import scene: replace the session by one saved with Export → Scene."""
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self, "Import scene", "", f"Scene (*{SCENE_SUFFIX})"
            )
        if not path:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        released = False
        try:
            # free the old volume first only if the memory cannot hold both
            released = self._release_for(scene_volume_nbytes(path))
            scene = load_scene(path)
        except (OSError, ValueError, KeyError) as exc:
            QApplication.restoreOverrideCursor()
            note = "\n\nThe volume shown was released to make room for it." if released else ""
            QMessageBox.warning(self, "Import", f"{Path(path).name}: {exc}{note}")
            return
        try:
            self.state.clear_rois()
            self.state.clear_results()
            self._open_polygon = None
            self.set_volume(scene.volume, scene.spacing)
            self.source = None  # not read from images: Edit → Axes works in memory
            s = self.state
            s.window = tuple(scene.window)
            s.slices = [min(max(0, int(k)), n - 1) for k, n in zip(scene.slices, s.shape,
                                                                    strict=True)]  # fmt: skip
            s.visible = list(scene.visible)
            s.rois = list(scene.rois)
            s.roi_visible = list(scene.roi_visible)
            s.roi_colors = list(scene.roi_colors) or [roi_color(i) for i in range(len(s.rois))]
            self.panel.sync()
            self._window_changed()
            for axis in range(3):
                self._slice_changed(axis)
            self.view3d.update_visibility()
            self.roi_panel.sync()
            self.roi_panel.roisChanged.emit()
            for layer in scene.results:
                self.add_result(layer)
        finally:
            QApplication.restoreOverrideCursor()
        self.statusBar().showMessage(
            f"Opened {Path(path).name}: {len(scene.rois)} regions, {len(scene.results)} results",
            8000,
        )
        if scene.skipped:
            left_out = "\n".join(scene.skipped)
            QMessageBox.warning(self, "Import", f"Left out:\n{left_out}")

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
        self.source = None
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

        The volume shown is released when reading starts if the memory cannot hold both,
        so that a large volume is never held twice; otherwise it is kept until the new one
        is read.
        """
        dialog = ImportDialog(self, before_read=self._release_for)
        accepted = dialog.exec() == ImportDialog.DialogCode.Accepted
        volume, spacing, settings = dialog.volume, dialog.spacing, dialog.import_settings
        # the dialog is a child of this window: drop its reference to the volume and delete
        # it, or the volume would outlive clear_volume() and be held twice on the next read
        dialog.volume = None
        dialog.deleteLater()
        if accepted and volume is not None:
            # new images: the regions and results of the old ones do not carry over
            self.state.clear_rois()
            self.state.clear_results()
            self._open_polygon = None
            self.set_volume(volume, spacing)
            self.source = settings

    def _release_for(self, nbytes: int) -> bool:
        """Release the volume shown if the memory cannot also hold ``nbytes`` more (or is
        not known); True if it was released. A volume kept stays shown if the new one
        fails to read or its reading is stopped."""
        if self.state.volume is None:
            return False
        free = available_memory()
        if free is not None and nbytes <= 0.9 * free:
            return False
        self.clear_volume()
        return True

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
        if self.source is None:
            free = available_memory()
            if free is not None and self.state.volume.nbytes > 0.9 * free:
                QMessageBox.warning(
                    self, "Axes", "Not enough memory for a second copy of the volume."
                )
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
            f"{nx} × {ny} × {nz} (x × y × z)   {s.volume.dtype}   voxel {sx:g} × {sy:g} × {sz:g}"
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
