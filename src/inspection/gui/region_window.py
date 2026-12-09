"""Shared parts of the segmentation windows (Analysis → Segmentation).

:class:`RegionWindow` is a window that works on the slices of one region: a region picker,
the plane of the slices (normal to the region's axis by default, or to any array axis),
a slice slider, a computation in a thread with progress, and ``resultReady`` for the
result. A window can also take an earlier run back (:meth:`SliceWindow.edit`, from
Results → Edit): its settings are restored, and running again replaces the run's results.
:class:`SliceCanvas` shows one slice (grey, dimmed outside the region) with
overlays, zoomed by the wheel and panned by the middle button.
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QLineF, QPointF, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QGraphicsLineItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from inspection.gui.results import OBJECT_COLORS
from inspection.gui.runs import TOOLS, new_run
from inspection.gui.state import AXES, ViewerState
from inspection.gui.worker import start_read
from inspection.roi import Roi

__all__ = [
    "objects_overlay",
    "RegionWindow",
    "SliceCanvas",
    "SliceWindow",
    "rgb",
    "rgba_pixmap",
    "same_shape",
    "swatch",
]


def rgb(color: str) -> tuple[int, int, int]:
    q = color.lstrip("#")
    return tuple(int(q[i : i + 2], 16) for i in (0, 2, 4))


def swatch(color: str) -> QIcon:
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor(color))
    return QIcon(pixmap)


def rgba_pixmap(rgba: np.ndarray) -> QPixmap:
    """A pixmap from an ``(H, W, 4)`` uint8 RGBA array (copied)."""
    h, w = rgba.shape[:2]
    data = np.ascontiguousarray(rgba)
    image = QImage(data.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(image.copy())


def objects_overlay(labels: np.ndarray, alpha: int) -> np.ndarray:
    """RGBA of object labels in the cycling object colours, transparent background."""
    index = np.where(labels > 0, (labels - 1) % 255 + 1, 0)
    rgba = np.empty(labels.shape + (4,), np.uint8)
    rgba[..., :3] = _OBJECT_RGB[index]
    rgba[..., 3] = np.where(labels > 0, alpha, 0)
    return rgba


_OBJECT_RGB = np.array([(0, 0, 0)] + [rgb(c) for c in OBJECT_COLORS], np.uint8)


def same_shape(a: Roi | None, b: Roi | None) -> bool:
    """Same region apart from its name."""
    return a is not None and b is not None and replace(a, name="") == replace(b, name="")


class SliceCanvas(QGraphicsView):
    """One slice and overlays above it; wheel zooms, middle button pans.

    The slice fills the view (and follows its size) until the wheel zooms; a double
    click fits it again.
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        self.setBackgroundBrush(QColor("#202020"))
        self.grey_item = self.add_layer()
        self.mask: np.ndarray | None = None
        self._pan: QPointF | None = None
        self.auto_fit = True  # fill the view until the user zooms
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

    def fit(self) -> None:
        """Fit the slice to the view (and keep it fitted)."""
        self.auto_fit = True
        rect = self.scene().sceneRect()
        if rect.width() > 0 and rect.height() > 0:
            self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.auto_fit:
            self.fit()

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.fit()

    def add_layer(self) -> QGraphicsPixmapItem:
        """A new pixmap layer above the previous ones."""
        item = QGraphicsPixmapItem()
        item.setZValue(len(self.scene().items()))
        self.scene().addItem(item)
        return item

    def show_grey(self, grey: np.ndarray, mask: np.ndarray, fit: bool = False) -> None:
        """Show a slice: ``grey`` uint8, dimmed where ``mask`` is False."""
        g = np.where(mask, grey, (grey * 0.35).astype(np.uint8))
        rgba = np.empty(grey.shape + (4,), np.uint8)
        rgba[..., :3] = g[..., None]
        rgba[..., 3] = 255
        self.grey_item.setPixmap(rgba_pixmap(rgba))
        self.mask = mask
        self.scene().setSceneRect(0, 0, grey.shape[1], grey.shape[0])
        if fit or self.auto_fit:
            self.fit()

    def clear(self) -> None:
        """Show nothing: the slice and its layers emptied, marks and lines removed."""
        for item in self.scene().items():
            if isinstance(item, QGraphicsPixmapItem):
                item.setPixmap(QPixmap())
            elif isinstance(item, QGraphicsPathItem):
                item.setPath(QPainterPath())
            elif isinstance(item, QGraphicsLineItem):
                item.setLine(QLineF())
        self.mask = None

    def _pixel(self, pos) -> tuple[float, float]:
        p = self.mapToScene(pos)
        return p.y(), p.x()  # (row, column), continuous

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan = event.position()

    def mouseMoveEvent(self, event) -> None:
        if self._pan is not None:
            d = event.position() - self._pan
            self._pan = event.position()
            h, v = self.horizontalScrollBar(), self.verticalScrollBar()
            h.setValue(h.value() - round(d.x()))
            v.setValue(v.value() - round(d.y()))

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan = None

    def wheelEvent(self, event) -> None:
        self.auto_fit = False
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)


class SliceWindow(QMainWindow):
    """A window showing a stack of slices ``self.stack`` ``(n, H, W)`` with a slider.

    Subclasses build their controls in ``self.controls``, call :meth:`_assemble` with the
    canvas, set ``self.stack``, ``self.mask``, ``self.axis`` and ``self.first`` (the
    volume index of slice 0) and implement :meth:`_show_slice` and :meth:`_enable`.
    ``resultReady`` carries a finished result; :meth:`_run` computes in a thread.

    :meth:`edit` takes an earlier run back (subclasses implement :meth:`_restore_run`);
    while it is edited, the results made carry its run id (:meth:`_tags`), so they replace
    it. "New run instead" stops editing.
    """

    resultReady = Signal(object)

    def __init__(self, state: ViewerState, title: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowTitle(f"inspection: {title}")
        self.resize(1150, 760)
        self.state = state
        self.axis: int | None = None  # the slices are normal to this array axis
        self.first = 0  # volume index (along axis) of slice 0
        self.stack: np.ndarray | None = None  # the slices, (n, H, W) view
        self.mask: np.ndarray | None = None  # their mask, (H, W) or one per slice (n, H, W)
        self._thread = self._worker = None

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(lambda _: self._show_slice())
        self.slice_info = QLabel()
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setVisible(False)
        self.stop_button.clicked.connect(self._stop)
        self.busy = QLabel()
        self.busy.setStyleSheet("color: gray")
        self.busy.setWordWrap(True)
        self._step = ""  # what the computation says it is doing
        self._started = 0.0
        self._clock = QTimer(self)  # the elapsed time under the progress bar
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self._show_busy)
        self.controls = QWidget()
        self.editing = None  # a result of the run being edited, or None
        self.edit_info = QLabel()
        self.edit_info.setWordWrap(True)
        new = QPushButton("New run instead")
        new.setToolTip("Stop editing: running adds a new result instead of replacing")
        new.clicked.connect(self.stop_editing)
        self.edit_bar = QWidget()
        self.edit_bar.setStyleSheet("background: rgba(230, 159, 0, 0.18)")  # light or dark
        eb = QHBoxLayout(self.edit_bar)
        eb.addWidget(self.edit_info, 1)
        eb.addWidget(new)
        self.edit_bar.setVisible(False)

    def _assemble(self, canvas: QWidget) -> None:
        """Lay out ``self.controls`` on the left and the canvas with the slider."""
        side = QWidget()
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.addWidget(self.edit_bar)
        scroll = QScrollArea()  # the controls may be taller than the screen
        scroll.setWidget(self.controls)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sv.addWidget(scroll, 1)
        sv.addWidget(self.progress)
        sv.addWidget(self.stop_button)
        sv.addWidget(self.busy)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(canvas, 1)
        rv.addWidget(self.slider)
        rv.addWidget(self.slice_info)
        split = QSplitter()
        split.addWidget(side)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([320, 830])
        self.setCentralWidget(split)

    @staticmethod
    def _spin(lo: int, hi: int, value: int, tip: str) -> QSpinBox:
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setValue(value)
        s.setToolTip(tip)
        s.setKeyboardTracking(False)
        return s

    # --- hooks --------------------------------------------------------------------------

    def _show_slice(self, fit: bool = False) -> None:
        raise NotImplementedError

    def _enable(self) -> None:
        raise NotImplementedError

    # --- editing a run -------------------------------------------------------------------

    def edit(self, layer) -> str:
        """Take back the run of ``layer`` (which has a run id): its settings into the form;
        what is run from now on replaces it. Returns what could not be restored, or ""."""
        self.editing = layer
        note = self._restore_run(layer)
        self.edit_info.setText(f"Editing <b>{layer.name}</b>: running again replaces it.")
        self.edit_bar.setVisible(True)
        return note

    def _restore_run(self, layer) -> str:
        """Put the settings of the run of ``layer`` into the form; return what could not be
        restored, or ""."""
        raise NotImplementedError

    def stop_editing(self) -> None:
        self.editing = None
        self.edit_bar.setVisible(False)

    def _tags(self, tool: str) -> dict:
        """``tool`` and ``run`` for the parameters of the results about to be made: the run
        edited, if it is still among the results, else a new one."""
        assert tool in TOOLS
        run = None if self.editing is None else self.editing.params.get("run")
        if run is None or not any(r.params.get("run") == run for r in self.state.results):
            self.stop_editing()
            run = new_run()
        return {"tool": tool, "run": run}

    # --- slices -------------------------------------------------------------------------

    def slice_mask(self, k: int) -> np.ndarray:
        """The mask of slice ``k``, ``(H, W)``."""
        return self.mask if self.mask.ndim == 2 else self.mask[k]

    def _reset_slider(self) -> None:
        """Range the slider over the stack, at its middle."""
        n = 0 if self.stack is None else self.stack.shape[0]
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, n - 1))
        self.slider.setValue(n // 2)
        self.slider.blockSignals(False)

    def _grey(self, k: int) -> np.ndarray:
        """Slice ``k`` through the display window, uint8."""
        lo, hi = self.state.window
        g = (self.stack[k].astype(np.float32) - lo) * (255.0 / (hi - lo))
        return np.clip(g, 0, 255).astype(np.uint8)

    def _slice_text(self, extra: str = "") -> None:
        if self.stack is None:
            self.slice_info.setText("")
            return
        k = self.slider.value()
        text = f"Slice {AXES[self.axis]} = {self.first + k}  ({k + 1} of {self.stack.shape[0]})"
        self.slice_info.setText(text + (f"   ·   {extra}" if extra else ""))

    # --- threads ------------------------------------------------------------------------

    def _run(self, compute, done, what: str, stoppable: bool = False) -> None:
        """Run ``compute(progress)`` off the GUI thread, then ``done(result)``."""
        if self._thread is not None:
            return
        self._step, self._started = "", time.monotonic()
        self.busy.setText(f"{what}...")
        self._clock.start()
        self.progress.setRange(0, 0)
        self.progress.setVisible(True)
        self.stop_button.setVisible(stoppable)
        thread, worker = start_read(self, compute, 0, "")
        self._thread, self._worker = thread, worker
        self._slots = (done, what)
        # signals go to methods of this window, so the slots run in the GUI thread
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.progressed.connect(self._on_progress)
        worker.message.connect(self._on_message)
        self._enable()
        thread.start()

    def _finish(self, text: str = "") -> None:
        self._thread.wait()
        self._thread = self._worker = None
        self._clock.stop()
        self.busy.setText(text)
        self.progress.setVisible(False)
        self.stop_button.setVisible(False)
        self._enable()

    @Slot(object)
    def _on_done(self, result) -> None:
        self._finish()
        self._slots[0](result)

    @Slot(str)
    def _on_failed(self, message: str) -> None:
        self._finish()
        QMessageBox.critical(self, self._slots[1], message)

    @Slot()
    def _on_cancelled(self) -> None:
        self._finish(f"{self._slots[1]}: stopped")

    @Slot(int, int)
    def _on_progress(self, done: int, total: int) -> None:
        self.progress.setRange(0, total)
        self.progress.setValue(done)

    @Slot(str)
    def _on_message(self, text: str) -> None:
        self._step = text
        self._show_busy()

    def _show_busy(self) -> None:
        """What is being done, and for how long."""
        if self._thread is None:
            return
        seconds = int(time.monotonic() - self._started)
        clock = f"{seconds // 60}:{seconds % 60:02d}"
        what = self._slots[1]
        self.busy.setText(
            f"{what}: {self._step} ({clock})" if self._step else f"{what}... ({clock})"
        )

    def _stop(self) -> None:
        if self._worker is not None:
            self._worker.stop = True

    def closeEvent(self, event) -> None:
        if self._thread is not None:
            self._stop()
            self._thread.wait()
        self.stop_editing()
        super().closeEvent(event)


class RegionWindow(SliceWindow):
    """A window working on the slices of one region of interest.

    Adds ``self.region`` and ``self.plane`` (for the subclass to lay out); subclasses
    implement :meth:`_region_reset` (forget what belongs to the previous region or plane)
    and :meth:`_region_loaded` (the new slices are in). Call :meth:`refresh_rois` when the
    regions change and :meth:`reset` when the volume does.
    """

    def __init__(self, state: ViewerState, title: str, parent: QWidget | None = None):
        super().__init__(state, title, parent)
        self.roi: Roi | None = None
        self.region = QComboBox()
        self.region.currentIndexChanged.connect(self._region_changed)
        self.plane = QComboBox()
        for a, name in enumerate(("y–x", "z–x", "z–y")):
            self.plane.addItem(f"{name}  (normal to {AXES[a]})", a)
        self.plane.setToolTip(
            "Plane of the slices: normal to the region's axis by default, or to another axis"
        )
        self.plane.currentIndexChanged.connect(self._plane_changed)

    def _region_reset(self) -> None:
        """Forget what belongs to the previous region or plane."""

    def _region_loaded(self) -> None:
        """The slices of a new region or plane are in (``self.stack`` may be None)."""

    # --- regions ------------------------------------------------------------------------

    def refresh_rois(self) -> None:
        """Refill the region list; keep the region shown (and the work on it) if its shape
        is unchanged (a rename keeps it)."""
        s = self.state
        self.region.blockSignals(True)
        self.region.clear()
        index = -1
        if s.volume is not None:
            for i, (roi, color) in enumerate(zip(s.rois, s.roi_colors, strict=True)):
                self.region.addItem(swatch(color), roi.name, roi)
                if index < 0 and same_shape(roi, self.roi):
                    index = i
        self.region.setCurrentIndex(index if index >= 0 else (0 if s.rois else -1))
        self.region.blockSignals(False)
        if index >= 0:
            self.roi = s.rois[index]  # its name may have changed
        else:
            self._region_changed()

    def reset(self) -> None:
        """Forget the region and the work on it (the volume changed)."""
        self.roi = None
        self.refresh_rois()

    def _region_changed(self) -> None:
        roi = self.region.currentData()
        if self.editing is not None and self.region.currentIndex() >= 0 and self.isVisible():
            self.stop_editing()  # another region chosen: no longer the run edited
        if same_shape(roi, self.roi):
            self.roi = roi
            return
        self.roi = roi
        if roi is not None:
            self.plane.blockSignals(True)
            self.plane.setCurrentIndex(roi.axis)  # a new region: its own axis
            self.plane.blockSignals(False)
        self._load()

    def _plane_changed(self) -> None:
        if self.plane.currentData() != self.axis:
            self._load()

    def _load(self) -> None:
        """Take the slices of the region normal to the chosen plane."""
        self._region_reset()
        s, roi = self.state, self.roi
        self.axis = self.plane.currentData()
        if roi is None or s.volume is None:
            self.stack = self.mask = None
        else:
            self.stack, self.mask = roi.slices(s.volume, self.axis)
            if self.stack.size == 0 or not self.mask.any():
                self.stack = self.mask = None
            else:
                self.first = roi.bounds(s.shape)[self.axis].start
        self._region_loaded()
        self._reset_slider()
        self._show_slice(fit=True)
        self._enable()

    def _select_run_region(self, layer) -> str:
        """Load the region and plane a run of ``layer`` was made on: the region of its name
        and bounds, else of its bounds, else of its name. Returns "" if it was found
        unchanged, else what is wrong (the slices are then of another region, or none)."""
        s = self.state
        rois = s.rois if s.volume is not None else []
        bounds = tuple(layer.bounds)
        same = [i for i, r in enumerate(rois) if tuple(r.bounds(s.shape)) == bounds]
        named = [i for i, r in enumerate(rois) if r.name == layer.region]
        both = [i for i in same if i in named]
        index = (both or same or named or [None])[0]
        if index is None:
            return f"The region {layer.region} is gone."
        axis = AXES.index(layer.params.get("axis", "z"))
        self.region.blockSignals(True)
        self.region.setCurrentIndex(index)
        self.region.blockSignals(False)
        self.roi = rois[index]
        self.plane.blockSignals(True)
        self.plane.setCurrentIndex(axis)
        self.plane.blockSignals(False)
        self._load()
        if not same:
            return f"The region {layer.region} has changed since the run."
        return ""

    def _region_color(self) -> str:
        if self.roi in self.state.rois:
            return self.state.roi_colors[self.state.rois.index(self.roi)]
        return "#555555"
