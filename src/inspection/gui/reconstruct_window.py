"""Analysis → UD fibre tracking → Reconstruct binarized image: a clean 3D image of the
fibres, redrawn from their centre lines and diameter, in its own window.

The input is a tracked fibres result (UD fibre tracking, or imported). Each fibre is drawn
as a cylinder of the diameter around its centre line
(:func:`~inspection.plugin.ud_fiber_track.reconstruct.reconstruct`); a gap keeps touching
fibres apart. The preview redraws the slice shown, next to the original with the fibres'
outlines over it. "Reconstruct all slices" adds two results: the binarized image (classes
Fibre and Matrix) and the fibres one by one (one label per fibre).
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from scipy import ndimage

from inspection.gui.region_window import (
    SliceCanvas,
    SliceWindow,
    objects_overlay,
    rgba_pixmap,
    swatch,
)
from inspection.gui.results import LabelLayer, ObjectLayer, describe
from inspection.gui.runs import same_run
from inspection.gui.state import ViewerState
from inspection.plugin.ud_fiber_track.reconstruct import reconstruct, volume_fraction

__all__ = ["ReconstructWindow"]

FIBRE_COLOR, MATRIX_COLOR = "#E69F00", "#56B4E9"


def usable(r) -> bool:
    """Tracked fibres along z with centre lines."""
    return (
        isinstance(r, ObjectLayer)
        and r.lines is not None
        and r.params.get("axis", "z") == "z"
        and not r.params.get("reconstructed", False)
    )


def _dspin(lo: float, hi: float, value: float, tip: str) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(1)
    s.setSingleStep(0.5)
    s.setValue(value)
    s.setKeyboardTracking(False)
    s.setToolTip(tip)
    return s


class ReconstructWindow(SliceWindow):
    """Reconstruct a binarized image from tracked fibres. ``resultReady`` is emitted twice
    by "Reconstruct all slices" (the classes, then the fibres); call :meth:`refresh` when
    the results change."""

    def __init__(self, state: ViewerState, parent: QWidget | None = None):
        super().__init__(state, "Reconstruct binarized image", parent)
        self.axis = 0
        self.layer: ObjectLayer | None = None
        self.lines: tuple[np.ndarray, np.ndarray] | None = None  # stack coordinates
        self.preview: np.ndarray | None = None  # labels of the slice shown

        self.source = QComboBox()
        self.source.setToolTip("Tracked fibres (Analysis → UD fibre tracking → Track)")
        self.source.currentIndexChanged.connect(self._source_changed)
        self.diameter = _dspin(0.5, 1000.0, 10.0, "Fibre diameter [pixels]")
        self.diameter.valueChanged.connect(lambda _: self._show_slice())
        self.gap = _dspin(0.0, 100.0, 0.0, "Least matrix width kept between touching fibres "
                          "[pixels]; 0: they touch")  # fmt: skip
        self.gap.valueChanged.connect(lambda _: self._show_slice())
        self.source_info = QLabel()
        self.source_info.setWordWrap(True)
        self.source_info.setStyleSheet("color: gray")
        inputs = QGroupBox("Fibres")
        f = QFormLayout(inputs)
        f.addRow("Result", self.source)
        f.addRow("Diameter [px]", self.diameter)
        f.addRow("Gap [px]", self.gap)
        f.addRow(self.source_info)
        note = QLabel(
            "Each fibre is a cylinder of the diameter around its centre line: a tilted fibre "
            "cuts the slice as an ellipse. Where cylinders overlap, a pixel goes to the "
            "nearest centre line."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: gray")
        f.addRow(note)

        self.show_outline = QCheckBox("Outlines on the original")
        self.show_outline.setChecked(True)
        self.show_outline.toggled.connect(self._draw)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(80)
        self.opacity.valueChanged.connect(self._draw)
        self.preview_info = QLabel()
        self.preview_info.setWordWrap(True)
        display = QGroupBox("Preview")
        d = QFormLayout(display)
        d.addRow(self.show_outline)
        d.addRow("Opacity", self.opacity)
        d.addRow(self.preview_info)

        self.apply_button = QPushButton("Reconstruct all slices")
        self.apply_button.clicked.connect(self.apply)
        self.result_info = QLabel()
        self.result_info.setWordWrap(True)

        left = QVBoxLayout(self.controls)
        left.addWidget(inputs)
        left.addWidget(display)
        left.addStretch(1)
        left.addWidget(self.apply_button)
        left.addWidget(self.result_info)

        self.original = SliceCanvas()
        self.outline_item = self.original.add_layer()
        self.binary = SliceCanvas()
        views = QSplitter()
        for title, canvas in (("Original", self.original), ("Reconstructed", self.binary)):
            box = QWidget()
            v = QVBoxLayout(box)
            v.setContentsMargins(0, 0, 0, 0)
            v.addWidget(QLabel(title))
            v.addWidget(canvas, 1)
            views.addWidget(box)
        self._assemble(views)
        self.refresh()

    # --- input --------------------------------------------------------------------------

    def refresh(self) -> None:
        """Refill the list of fibres; keep the one shown if it is still there."""
        current = self.layer
        self.source.blockSignals(True)
        self.source.clear()
        index = -1
        for r in self.state.results:
            if usable(r):
                self.source.addItem(swatch(r.color), r.name, r)
                if same_run(r, current) and index < 0:
                    index = self.source.count() - 1
        self.source.setCurrentIndex(index if index >= 0 else (0 if self.source.count() else -1))
        self.source.blockSignals(False)
        if index < 0 or self.source.currentData() is not current:
            self._source_changed()  # gone, or its run made again

    def _restore_run(self, layer) -> str:
        p = layer.params
        self.refresh()
        run, part, name = p.get("source_run"), p.get("source_part", 0), p.get("source")
        i = next(
            (
                j
                for j in range(self.source.count())
                if run is not None
                and self.source.itemData(j).params.get("run") == run
                and self.source.itemData(j).params.get("part", 0) == part
            ),
            next((j for j in range(self.source.count()) if self.source.itemText(j) == name), -1),
        )
        note = ""
        if i < 0:
            note = f"Its fibres, {name}, are gone."
        else:
            self.source.blockSignals(True)
            self.source.setCurrentIndex(i)
            self.source.blockSignals(False)
            self._source_changed()
        for spin, key in ((self.diameter, "diameter"), (self.gap, "gap")):
            if p.get(key) is not None:
                spin.setValue(float(p[key]))
        return note

    def reset(self) -> None:
        """The volume changed: forget the fibres."""
        self.layer = None
        self.refresh()

    def _source_changed(self) -> None:
        layer = self.source.currentData()
        self.layer = layer
        s = self.state
        if layer is None or s.volume is None:
            self.stack = self.mask = self.lines = None
            self.source_info.setText("Track fibres first (Analysis → UD fibre tracking → Track).")
        else:
            b = layer.bounds
            self.first = b[0].start
            self.stack = s.volume[b]
            self.mask = np.ones(self.stack.shape[1:], bool)
            points, offsets = layer.lines
            start = np.array([sl.start for sl in b], np.float64)
            self.lines = (points - start, np.asarray(offsets, np.int64))
            d = layer.params.get("diameter")
            if d:
                self.diameter.blockSignals(True)
                self.diameter.setValue(float(d))
                self.diameter.blockSignals(False)
            n_lines = len(offsets) - 1
            self.source_info.setText(
                f"{n_lines:,} fibres in {layer.region}, {self.stack.shape[0]} slices along z."
            )
        self._reset_slider()
        self._show_slice(fit=True)
        self._enable()

    # --- preview ------------------------------------------------------------------------

    def _show_slice(self, fit: bool = False) -> None:
        if self.stack is None:
            for canvas in (self.original, self.binary):
                canvas.clear()
            self.preview = None
            self.preview_info.setText("")
            self._slice_text()
            return
        k = self.slider.value()
        self.original.show_grey(self._grey(k), self.mask, fit=fit)
        self.preview = reconstruct(
            *self.lines, self.stack.shape, self.diameter.value(), self.gap.value(), (k, k + 1)
        )[0]
        white = np.where(self.preview > 0, 255, 0).astype(np.uint8)
        self.binary.show_grey(white, self.mask, fit=fit)
        vf = volume_fraction(self.preview)
        self.preview_info.setText(f"Fibre fraction of this slice: {vf:.3f}")
        self._slice_text()
        self._draw()

    def _draw(self) -> None:
        if self.preview is None or not self.show_outline.isChecked():
            self.outline_item.setPixmap(QPixmap())
            return
        lab = self.preview
        edge = (lab > 0) & ~ndimage.binary_erosion(lab > 0, iterations=1, border_value=1)
        edge |= (lab > 0) & (ndimage.grey_erosion(lab, size=3) != lab)  # between fibres
        alpha = round(255 * self.opacity.value() / 100.0)
        self.outline_item.setPixmap(rgba_pixmap(objects_overlay(np.where(edge, lab, 0), alpha)))

    def _enable(self) -> None:
        running = self._thread is not None
        self.controls.setEnabled(not running)
        self.apply_button.setEnabled(not running and self.lines is not None)

    # --- apply --------------------------------------------------------------------------

    def apply(self) -> None:
        """Reconstruct every slice (in a thread), then emit the two results."""
        layer = self.layer
        if layer is None or self.lines is None:
            return
        lines, shape = self.lines, self.stack.shape
        d, gap = self.diameter.value(), self.gap.value()
        tags = self._tags("reconstruct")

        def compute(progress):
            return reconstruct(*lines, shape, d, gap, progress=progress)

        def done(labels: np.ndarray) -> None:
            vf = volume_fraction(labels)
            how = f"from {layer.name}: cylinders of {d:g} px" + (
                f", {gap:g} px apart at least" if gap > 0 else ""
            )
            self.result_info.setText(f"Reconstructed {how}. Fibre volume fraction {vf:.3f}.")
            params = {
                "axis": "z",
                "source": layer.name,
                "source_run": layer.params.get("run"),
                "source_part": layer.params.get("part", 0),
                "source_made": layer.params.get("made"),
                "diameter": d,
                "gap": gap,
                "reconstructed": True,
                **tags,
                "parts": 2,
            }
            classes = np.where(labels > 0, 1, 2).astype(np.uint8)
            self.resultReady.emit(
                LabelLayer(
                    name=f"Reconstructed · {layer.region}",
                    region=layer.region,
                    params={**params, "part": 0},
                    bounds=layer.bounds,
                    labels=classes,
                    classes=["Fibre", "Matrix"],
                    colors=[FIBRE_COLOR, MATRIX_COLOR],
                    color=layer.color,
                )
            )
            sizes = np.bincount(labels.ravel())[1:]
            self.resultReady.emit(
                ObjectLayer(
                    name=f"Fibres (reconstructed) · {layer.region}",
                    region=layer.region,
                    params={**params, "tracked": True, "part": 1},
                    bounds=layer.bounds,
                    labels=labels,
                    summary=f"Fibres reconstructed {how}; fibre volume fraction {vf:.3f}.",
                    color=layer.color,
                    stats={"size (voxels)": describe(sizes[sizes > 0])},
                )
            )

        self._run(compute, done, "Reconstructing", stoppable=False)
