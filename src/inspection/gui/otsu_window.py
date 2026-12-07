"""Analysis → Segmentation → Otsu: threshold a region and split touching objects.

Pick a region; its slices (normal to the region's axis) are shown on the right with the
objects of the slice shown, recomputed as the parameters change:

* **Threshold**: Otsu's threshold of the region (:func:`~inspection.segmentation.otsu_threshold`),
  or any value typed in; the bright phase (fibres) or the dark phase (voids).
* **Split touching objects**: a 2D watershed of each slice
  (:func:`~inspection.segmentation.split`); the minimum distance is about the radius of one
  object. Unticked, the objects are the connected components.

"Apply to region" labels every slice of the region
(:func:`~inspection.segmentation.split_stack`) and adds the objects to the Results panel.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCursor, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from inspection.gui.region_window import RegionWindow, SliceCanvas, objects_overlay, rgba_pixmap
from inspection.gui.results import ObjectLayer
from inspection.gui.state import AXES, ViewerState
from inspection.segmentation import binarize, otsu_threshold, split_stack

__all__ = ["OtsuWindow", "region_otsu"]

_OTSU_PIXELS = 50_000_000  # pixels sampled from the region for its Otsu threshold


def region_otsu(stack: np.ndarray, mask: np.ndarray) -> tuple[float, int]:
    """Otsu's threshold of a region's slices inside its mask (``(H, W)`` or one per slice).

    Evenly spaced slices are used, up to about 50 million pixels in all; returns the
    threshold and the number of slices used.
    """
    n = stack.shape[0]
    masks = np.broadcast_to(mask, stack.shape)
    mask = np.asarray(mask)
    per_slice = max(1, int(mask.sum()) // (n if mask.ndim == 3 else 1))  # mean pixels
    m = int(min(n, max(1, _OTSU_PIXELS // per_slice)))
    picks = np.unique(np.linspace(0, n - 1, m).round().astype(int))
    values = np.concatenate([stack[k][masks[k]] for k in picks])
    return otsu_threshold(values), picks.size


class OtsuWindow(RegionWindow):
    """Otsu threshold and watershed split. ``resultReady(ObjectLayer)`` is emitted by
    "Apply to region"."""

    def __init__(self, state: ViewerState, parent: QWidget | None = None):
        super().__init__(state, "Otsu segmentation", parent)
        self.otsu: float | None = None  # Otsu's threshold of the region
        self.preview: np.ndarray | None = None  # object labels of the slice shown
        self.canvas = SliceCanvas()
        self.overlay = self.canvas.add_layer()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(120)  # one preview after a burst of changes
        self._timer.timeout.connect(self._update_preview)

        # threshold
        self.phase = QComboBox()
        self.phase.addItem("Bright (fibres)", False)
        self.phase.addItem("Dark (voids)", True)
        self.phase.currentIndexChanged.connect(self._schedule)
        self.threshold = QDoubleSpinBox()
        self.threshold.setKeyboardTracking(False)
        self.threshold.valueChanged.connect(self._schedule)
        self.otsu_button = QPushButton("Otsu")
        self.otsu_button.setToolTip("Reset to Otsu's threshold of the region")
        self.otsu_button.clicked.connect(self._use_otsu)
        self.otsu_info = QLabel()
        self.otsu_info.setStyleSheet("color: gray")
        self.otsu_info.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.threshold, 1)
        row.addWidget(self.otsu_button)
        threshold_box = QGroupBox("Threshold")
        tf = QFormLayout(threshold_box)
        tf.addRow("Region", self.region)
        tf.addRow("Plane", self.plane)
        tf.addRow("Phase", self.phase)
        tf.addRow("Threshold", row)
        tf.addRow(self.otsu_info)

        # split
        self.split_box = QGroupBox("Split touching objects (watershed)")
        self.split_box.setCheckable(True)
        self.split_box.setChecked(True)
        self.split_box.toggled.connect(self._schedule)
        self.min_distance = self._spin(
            1, 200, 3, "Smallest distance between two object centres [pixels]; about the "
            "radius of one object. Larger merges more, smaller splits more."
        )  # fmt: skip
        self.min_distance.valueChanged.connect(self._schedule)
        sf = QFormLayout(self.split_box)
        sf.addRow("Min distance [px]", self.min_distance)

        # display
        self.show_objects = QCheckBox("Show objects")
        self.show_objects.setChecked(True)
        self.show_objects.toggled.connect(self._draw_overlay)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(50)
        self.opacity.valueChanged.connect(self._draw_overlay)
        display_box = QGroupBox("Display")
        df = QFormLayout(display_box)
        df.addRow(self.show_objects)
        df.addRow("Opacity", self.opacity)
        hint = QLabel("Wheel: zoom · middle button: pan")
        hint.setStyleSheet("color: gray")
        df.addRow(hint)

        self.apply_button = QPushButton("Apply to region")
        self.apply_button.clicked.connect(self.apply)

        left = QVBoxLayout(self.controls)
        left.addWidget(threshold_box)
        left.addWidget(self.split_box)
        left.addWidget(display_box)
        left.addStretch(1)
        left.addWidget(self.apply_button)
        self._assemble(self.canvas)
        self.refresh_rois()

    # --- parameters ---------------------------------------------------------------------

    def params(self) -> dict:
        """The parameters in the form."""
        t = self.threshold.value()
        return {
            "threshold": t,
            "method": "Otsu" if self.otsu is not None and t == self.otsu else "manual",
            "dark": bool(self.phase.currentData()),
            "min_distance": self.min_distance.value() if self.split_box.isChecked() else None,
        }

    def _restore_run(self, layer) -> str:
        note = self._select_run_region(layer)
        p = layer.params
        self.phase.setCurrentIndex(self.phase.findData(bool(p.get("dark", False))))
        if self.stack is not None and p.get("method") != "Otsu":
            self.threshold.setValue(float(p["threshold"]))  # Otsu's: of the region as now
        self.split_box.setChecked(p.get("min_distance") is not None)
        if p.get("min_distance") is not None:
            self.min_distance.setValue(int(p["min_distance"]))
        return note

    def _region_reset(self) -> None:
        self.otsu = None
        self.preview = None

    def _region_ready(self) -> None:
        """New region: the threshold's range and Otsu's value."""
        if self.stack is None:
            self.otsu_info.setText("Choose a region (Analysis → Regions of interest).")
            return
        integer = np.issubdtype(self.stack.dtype, np.integer)
        if integer:
            info = np.iinfo(self.stack.dtype)
            lo, hi = float(info.min), float(info.max)
        else:
            lo, hi = -1e12, 1e12
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            self.otsu, used = region_otsu(self.stack, self.mask)
        finally:
            QApplication.restoreOverrideCursor()
        self.threshold.blockSignals(True)
        self.threshold.setDecimals(0 if integer else 4)
        self.threshold.setRange(lo, hi)
        self.threshold.setValue(self.otsu)
        self.threshold.blockSignals(False)
        self.otsu_info.setText(
            f"Otsu's threshold of the region: {self.otsu:g} "
            f"({used} of {self.stack.shape[0]} slices)"
        )

    def _use_otsu(self) -> None:
        if self.otsu is not None:
            self.threshold.setValue(self.otsu)

    def _region_loaded(self) -> None:
        self._region_ready()  # a new region or plane (a rename keeps the threshold)

    # --- preview ------------------------------------------------------------------------

    def _schedule(self) -> None:
        self._timer.start()

    def slice_objects(self, k: int) -> np.ndarray:
        """Object labels of slice ``k`` with the current parameters."""
        p = self.params()
        binary = binarize(self.stack[k], p["threshold"], p["dark"]) & self.slice_mask(k)
        return split_stack(binary[None], p["min_distance"])[0]

    def _show_slice(self, fit: bool = False) -> None:
        if self.stack is None:
            self.canvas.clear()
            self.preview = None
            self._slice_text()
            return
        k = self.slider.value()
        self.canvas.show_grey(self._grey(k), self.slice_mask(k), fit=fit)
        if self.otsu is not None:
            self._update_preview()

    def _update_preview(self) -> None:
        self._timer.stop()
        if self.stack is None or self.otsu is None:
            return
        self.preview = self.slice_objects(self.slider.value())
        self._draw_overlay()
        self._slice_text(f"{int(self.preview.max()):,} objects in this slice")

    def _draw_overlay(self) -> None:
        if self.preview is None or not self.show_objects.isChecked():
            self.overlay.setPixmap(QPixmap())
            return
        alpha = round(255 * self.opacity.value() / 100.0)
        self.overlay.setPixmap(rgba_pixmap(objects_overlay(self.preview, alpha)))

    def _enable(self) -> None:
        running = self._thread is not None
        self.controls.setEnabled(not running)
        self.apply_button.setEnabled(not running and self.stack is not None)

    # --- apply --------------------------------------------------------------------------

    def apply(self) -> None:
        """Label every slice of the region (in a thread), then emit ``resultReady``."""
        if self.stack is None:
            return
        self._update_preview()  # the parameters as shown
        roi, axis, stack, shape = self.roi, self.axis, self.stack, self.state.shape
        masks = np.broadcast_to(self.mask, stack.shape)
        p = self.params()
        params = {"axis": AXES[axis], **p, **self._tags("otsu"), "part": 0, "parts": 1}
        color = self._region_color()

        def compute(progress):
            out = np.zeros(stack.shape, dtype=np.int32)
            offset = 0
            n = stack.shape[0]
            for k in range(n):  # slice by slice: no binary copy of the whole region
                binary = binarize(stack[k], p["threshold"], p["dark"]) & masks[k]
                lab = split_stack(binary[None], p["min_distance"])[0]
                out[k] = np.where(lab > 0, lab + offset, 0)
                offset += int(lab.max())
                progress(k + 1, n)
            return np.ascontiguousarray(np.moveaxis(out, 0, axis))

        phase = "dark" if p["dark"] else "bright"
        split = (
            f"split by watershed, min distance {p['min_distance']} px"
            if p["min_distance"] is not None
            else "connected components"
        )
        summary = (
            f"Otsu, 2D in slices along {AXES[axis]}: threshold {p['threshold']:g} "
            f"({p['method']}), {phase} phase; {split}"
        )

        def done(labels):
            layer = ObjectLayer(
                name=f"Otsu · {roi.name}",
                region=roi.name,
                params=params,
                bounds=roi.bounds(shape),
                labels=labels,
                summary=summary,
                color=color,
            )
            self.resultReady.emit(layer)

        self._run(compute, done, "Labelling the region", stoppable=True)
