"""Analysis → InSegt: interactive segmentation of a region, in its own window.

Pick a region; its slices (normal to the region's axis, cropped to its cross-section) are
shown on the right. Name the classes in the list (click a colour to change it,
double-click a name to rename it, tick "Fibre" for the fibres' class); the selected class
is the brush. Drag on a few slices with the left button to paint (the right button erases;
the wheel zooms, the middle button pans). With a fibre class, a click at a fibre's centre
marks the fibre: a disk of the fibre diameter is painted, and its centre is learnt so
that touching fibres split into cross-sections.

"Build model" learns the features and the k-means tree of the region
(:class:`~inspection.plugin.insegt.segmenter.Segmenter`); from then on every stroke spreads
the annotations to the slice shown. "Apply to region" segments every slice of the region
and adds the result to the Results panel.

Each region and plane has one InSegt result: "Apply to region" overwrites the one made
there before (or adds it). Results → Edit brings a result's annotations and settings back;
nothing else changes.

Annotations are kept per region and plane: choosing another region keeps those drawn so
far (and brings them back on returning). With "Learn from the other regions" they also
train the model of the region shown: their slices go through its features and tree, so a
labelling drawn once serves every region of the volume.
"""

from __future__ import annotations

import os
from typing import NamedTuple

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGraphicsPathItem,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSlider,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from scipy import ndimage

from inspection.gui.region_window import (
    RegionWindow,
    SliceCanvas,
    objects_overlay,
    rgb,
    rgba_pixmap,
    swatch,
)
from inspection.gui.results import LabelLayer, ObjectLayer
from inspection.gui.roi_overlay import PALETTE
from inspection.gui.runs import new_run
from inspection.gui.state import AXES, ViewerState
from inspection.plugin.insegt.segmenter import Segmenter, Settings
from inspection.segmentation import split_at_peaks

__all__ = ["AnnotationCanvas", "InSegtWindow"]

_WORKERS = min(8, os.cpu_count() or 1)
PEAK_THRESHOLD = 0.5  # default smallest fibre probability of a cross-section's peak
BODY_THRESHOLD = 0.4  # default smallest fibre probability of its pixels


class _Kept(NamedTuple):
    """An annotated slice of a region not shown."""

    grey: np.ndarray
    """Its grey values, as in the volume."""
    mask: np.ndarray
    annotation: np.ndarray
    """The strokes, uint8 classes."""
    centres: list
    """The fibres marked, ``(row, column)``."""


class AnnotationCanvas(SliceCanvas):
    """One slice: grey image, segmentation and annotation, painted with the mouse.

    The annotation array given to :meth:`show_slice` is painted in place; ``strokeFinished``
    is emitted when a stroke or a click ends. A drag paints with the brush (left: the
    selected class, right: erase). A left click with a fibre class (``label`` in
    ``fibre_labels``) marks a fibre: its centre is added to ``centres`` (a list of
    ``(row, column)``, drawn as crosses) and a disk of radius ``fibre_radius`` is painted
    as the fibre. A right click on a marked fibre removes it (centre and disk).
    """

    strokeFinished = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.seg_item = self.add_layer()
        self.objects_item = self.add_layer()  # cross-sections at the probability peaks
        self.ann_item = self.add_layer()
        self.centres: list[tuple[float, float]] | None = None  # of the slice shown
        pen = QPen(QColor("#ff2020"))
        pen.setCosmetic(True)
        pen.setWidth(2)
        self.centre_item = QGraphicsPathItem()
        self.centre_item.setPen(pen)
        self.centre_item.setZValue(100)
        self.scene().addItem(self.centre_item)
        self.colors = np.zeros((1, 3), np.uint8)
        self.label = 1  # class painted by the left button
        self.fibre_labels: set[int] = set()  # classes a click marks a fibre of
        self.fibre_radius = 3.0  # of the disk a click paints [pixels]
        self.radius = 3
        self.opacity = 0.5  # segmentation overlay
        self.stroke_opacity = 0.5  # annotation strokes, so the image shows through
        self.show_segmentation = True
        self.editable = True
        self.annotation: np.ndarray | None = None
        self.segmentation: np.ndarray | None = None
        self._press = None  # (button, screen position, pixel) of a click not yet a drag
        self._painting: int | None = None  # label of the stroke in progress
        self._last: tuple[float, float] | None = None

    # --- content ------------------------------------------------------------------------

    def set_colors(self, colors: list[str]) -> None:
        """Class colours; label ``k`` is ``colors[k - 1]``."""
        self.colors = np.array([(0, 0, 0)] + [rgb(c) for c in colors], np.uint8)
        self._draw_annotation()
        self._draw_segmentation()

    def show_slice(
        self, grey: np.ndarray, mask: np.ndarray, annotation: np.ndarray, fit: bool = False
    ) -> None:
        """Show a slice: ``grey`` uint8, ``mask`` bool, ``annotation`` uint8 (painted)."""
        self.show_grey(grey, mask, fit=fit)
        self.annotation = annotation
        self.segmentation = None
        self._draw_annotation()
        self._draw_segmentation()

    def clear(self) -> None:
        super().clear()
        self.annotation = self.segmentation = None
        self.set_centres(None)

    def set_centres(self, centres: list[tuple[float, float]] | None) -> None:
        """The fibre centres of the slice shown (edited in place by clicks)."""
        self.centres = centres
        self._draw_centres()

    def _draw_centres(self) -> None:
        path = QPainterPath()
        for r, c in self.centres or ():
            for dr, dc in ((1.5, 0.0), (0.0, 1.5)):  # a cross, 3 px across
                path.moveTo(QPointF(c - dc, r - dr))
                path.lineTo(QPointF(c + dc, r + dr))
        self.centre_item.setPath(path)

    def set_segmentation(self, labels: np.ndarray | None) -> None:
        self.segmentation = labels
        self._draw_segmentation()

    def _overlay(self, labels: np.ndarray | None, alpha: int) -> QPixmap:
        if labels is None:
            return QPixmap()
        lab = np.minimum(labels, len(self.colors) - 1)
        rgba = np.empty(labels.shape + (4,), np.uint8)
        rgba[..., :3] = self.colors[lab]
        rgba[..., 3] = np.where(lab > 0, alpha, 0)
        return rgba_pixmap(rgba)

    def _draw_annotation(self) -> None:
        self.ann_item.setPixmap(self._overlay(self.annotation, round(255 * self.stroke_opacity)))

    def _draw_segmentation(self) -> None:
        shown = self.segmentation if self.show_segmentation else None
        self.seg_item.setPixmap(self._overlay(shown, round(255 * self.opacity)))

    def set_objects(self, labels: np.ndarray | None) -> None:
        """Show cross-sections (object labels) in their cycling colours, or nothing."""
        if labels is None:
            self.objects_item.setPixmap(QPixmap())
        else:
            alpha = round(255 * self.opacity)
            self.objects_item.setPixmap(rgba_pixmap(objects_overlay(labels, alpha)))

    # --- painting -----------------------------------------------------------------------

    def _stamp(
        self, r: float, c: float, label: int, radius: float | None = None, only: int | None = None
    ) -> None:
        """Paint a disk (of the brush, or ``radius``) inside the mask; with ``only``, just
        over the pixels of that label."""
        a = self.annotation
        rad = self.radius if radius is None else radius
        h, w = a.shape
        r0, r1 = max(0, int(r - rad)), min(h, int(r + rad) + 1)
        c0, c1 = max(0, int(c - rad)), min(w, int(c + rad) + 1)
        if r0 >= r1 or c0 >= c1:
            return
        rr = np.arange(r0, r1)[:, None] + 0.5 - r
        cc = np.arange(c0, c1)[None, :] + 0.5 - c
        disk = (rr * rr + cc * cc <= rad * rad) & self.mask[r0:r1, c0:c1]
        if only is not None:
            disk &= a[r0:r1, c0:c1] == only
        a[r0:r1, c0:c1][disk] = label

    def _stroke_to(self, r: float, c: float) -> None:
        if self._last is None:
            self._stamp(r, c, self._painting)
        else:
            r_prev, c_prev = self._last
            steps = max(1, int(np.hypot(r - r_prev, c - c_prev) / max(0.5, self.radius / 2)))
            for t in np.linspace(0.0, 1.0, steps + 1)[1:]:
                self._stamp(r_prev + t * (r - r_prev), c_prev + t * (c - c_prev), self._painting)
        self._last = (r, c)
        self._draw_annotation()

    def _nearest_centre(self, r: float, c: float, within: float) -> int | None:
        if not self.centres:
            return None
        pts = np.asarray(self.centres)
        d = np.hypot(pts[:, 0] - r, pts[:, 1] - c)
        return int(np.argmin(d)) if d.min() <= within else None

    def _click(self, button, r: float, c: float) -> None:
        """A click without a drag: mark or remove a fibre, else one dab of the brush."""
        if self.centres is not None:
            if button == Qt.MouseButton.LeftButton and self.label in self.fibre_labels:
                i = self._nearest_centre(r, c, self.fibre_radius / 2)
                if i is not None:  # clicked again near it: moved
                    del self.centres[i]
                self._stamp(r, c, self.label, self.fibre_radius)
                self.centres.append((r, c))
                self._draw_centres()
                self._draw_annotation()
                return
            if button == Qt.MouseButton.RightButton:
                i = self._nearest_centre(r, c, self.fibre_radius)
                if i is not None:
                    rc, cc = self.centres.pop(i)
                    h, w = self.annotation.shape
                    label = int(self.annotation[min(int(rc), h - 1), min(int(cc), w - 1)])
                    if label:
                        self._stamp(rc, cc, 0, self.fibre_radius, only=label)
                    self._draw_centres()
                    self._draw_annotation()
                    return
        self._painting = self.label if button == Qt.MouseButton.LeftButton else 0
        self._last = None
        self._stroke_to(r, c)
        self._painting = None

    def mousePressEvent(self, event) -> None:
        button = event.button()
        if button == Qt.MouseButton.MiddleButton:
            super().mousePressEvent(event)
            return
        if self.annotation is None or not self.editable:
            return
        if button in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            pos = event.position().toPoint()
            self._press = (button, pos, self._pixel(pos))

    def mouseMoveEvent(self, event) -> None:
        if self._pan is not None:
            super().mouseMoveEvent(event)
            return
        pos = event.position().toPoint()
        if self._press is not None:
            button, start, pixel = self._press
            if (pos - start).manhattanLength() < 4:
                return  # still a click
            self._press = None  # a drag: paint with the brush from where it began
            self._painting = self.label if button == Qt.MouseButton.LeftButton else 0
            self._last = None
            self._stroke_to(*pixel)
        if self._painting is not None:
            self._stroke_to(*self._pixel(pos))

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            super().mouseReleaseEvent(event)
        elif self._press is not None:
            button, _, pixel = self._press
            self._press = None
            self._click(button, *pixel)
            self.strokeFinished.emit()
        elif self._painting is not None:
            self._painting, self._last = None, None
            self.strokeFinished.emit()


class InSegtWindow(RegionWindow):
    """The InSegt plugin. ``resultReady(LabelLayer)`` is emitted by "Apply to region";
    call :meth:`refresh_rois` when the regions change and :meth:`reset` when the volume
    does.

    ``classes`` holds ``[name, colour, fibre]`` per class. A click with a fibre class marks
    a fibre (:class:`AnnotationCanvas`); the marked centres are learnt as a hidden class,
    label ``len(classes) + 1``, a disk of radius 0.2 d inside each fibre, counted as fibre.
    In the segmentation it is shown as the fibre class around it. The cross-sections are
    taken from the fibre probability (the fibre classes and the centre class), one at each
    of its peaks, not from the labels: a faint fibre the labels lose keeps its peak.
    """

    def __init__(self, state: ViewerState, parent: QWidget | None = None):
        super().__init__(state, "InSegt", parent)
        self.segmenter: Segmenter | None = None
        self._model_key = None  # (roi, axis, settings) the segmenter was built for
        self.annotations: dict[int, np.ndarray] = {}  # brush strokes per slice
        # the annotations of the other regions (and planes) of the volume, by (name, axis):
        # per slice its grey values, mask, strokes and marked centres
        self.library: dict[tuple[str, int], dict[int, _Kept]] = {}
        self._loaded: tuple[str, int] | None = None  # the region and plane shown
        self.centre_points: dict[int, list[tuple[float, float]]] = {}  # clicked fibres
        self.classes: list[list] = [["Fibre", PALETTE[0], True], ["Matrix", PALETTE[1], False]]
        self._shown: tuple[int, np.ndarray] | None = None  # slice index, its annotation
        self.canvas = AnnotationCanvas()
        self.canvas.strokeFinished.connect(self._stroke_finished)

        # region and model
        self.sigmas = QLineEdit("1, 2, 4")
        self.sigmas.setToolTip("Scales of the Gaussian derivative features [pixels]")
        self.branching = self._spin(2, 32, 5, "Children per node of the k-means tree")
        self.layers = self._spin(1, 8, 4, "Depth of the k-means tree")
        self.patch = self._spin(1, 51, 9, "Side of the propagation patch [pixels], odd")
        self.patch.setSingleStep(2)
        self.samples = self._spin(1000, 1_000_000, 30000, "Pixels sampled to build the tree")
        self.samples.setSingleStep(5000)
        for w in (self.branching, self.layers, self.patch, self.samples):
            w.valueChanged.connect(self._show_model)
        self.sigmas.textChanged.connect(self._show_model)
        self.diameter = QDoubleSpinBox()
        self.diameter.setRange(0.0, 1000.0)
        self.diameter.setDecimals(1)
        self.diameter.setSingleStep(0.5)
        self.diameter.setKeyboardTracking(False)
        self.diameter.setSpecialValueText("by hand")
        self.diameter.setToolTip(
            "Fibre diameter [pixels]: the disk a click paints as a fibre; also sets the "
            "feature scales (0.1, 0.2, 0.3 of it), the patch (about 0.9 of it) and the split "
            "distance (0.5), so the settings follow the pixel size. 'By hand' leaves them as "
            "typed, and a click paints a disk of twice the split distance"
        )
        self.diameter.valueChanged.connect(self._diameter_changed)
        self.borrow = QCheckBox("Learn from the other regions")
        self.borrow.setChecked(True)
        self.borrow.setToolTip(
            "Also learn from the slices annotated in other regions (and planes) of this "
            "volume: their annotations are kept when you change the region, and train the "
            "model of the region shown by what their pixels look like"
        )
        self.borrow.toggled.connect(self._relearn)
        self.forget_button = QPushButton("Forget them")
        self.forget_button.setToolTip("Drop the annotations kept from the other regions")
        self.forget_button.clicked.connect(self.forget_other_regions)
        self.build_button = QPushButton("Build model")
        self.build_button.clicked.connect(self.build)
        self.model_info = QLabel()
        self.model_info.setWordWrap(True)
        self.model_info.setStyleSheet("color: gray")
        model_box = QGroupBox("Model")
        mf = QFormLayout(model_box)
        mf.addRow("Region", self.region)
        mf.addRow("Plane", self.plane)
        mf.addRow("Fibre diameter [px]", self.diameter)
        mf.addRow("Feature σ", self.sigmas)
        borrow_row = QHBoxLayout()
        borrow_row.addWidget(self.borrow, 1)
        borrow_row.addWidget(self.forget_button)
        mf.addRow(borrow_row)
        mf.addRow("Tree branching", self.branching)
        mf.addRow("Tree layers", self.layers)
        mf.addRow("Patch size", self.patch)
        mf.addRow("Training pixels", self.samples)
        mf.addRow(self.build_button)
        mf.addRow(self.model_info)

        # classes
        self.class_list = QTreeWidget()
        self.class_list.setColumnCount(3)
        self.class_list.setHeaderHidden(True)
        self.class_list.setRootIsDecorated(False)
        self.class_list.setEditTriggers(QTreeWidget.EditTrigger.NoEditTriggers)
        header = self.class_list.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.class_list.currentItemChanged.connect(lambda *_: self._class_selected())
        self.class_list.itemClicked.connect(self._class_clicked)
        self.class_list.itemDoubleClicked.connect(
            lambda item, col: self.class_list.editItem(item, 1) if col == 1 else None
        )
        self.class_list.itemChanged.connect(self._class_edited)
        add, delete = QPushButton("Add"), QPushButton("Delete")
        add.clicked.connect(self.add_class)
        delete.clicked.connect(self.delete_class)
        self.delete_class_button = delete
        self.brush = self._spin(1, 100, 3, "Brush radius [pixels]")
        self.brush.setKeyboardTracking(True)  # cheap: a typed radius applies at once
        self.brush.valueChanged.connect(lambda r: setattr(self.canvas, "radius", r))
        self.brush.valueChanged.connect(lambda _: self._show_tool())
        self.tool = QLabel()
        self.tool.setToolTip("What the left button does")
        clear = QPushButton("Clear slice")
        clear.setToolTip("Erase the annotation and the fibres marked on the slice shown")
        clear.clicked.connect(self.clear_slice)
        class_box = QGroupBox("Classes")
        cv = QVBoxLayout(class_box)
        cv.addWidget(self.class_list)
        row = QHBoxLayout()
        row.addWidget(add)
        row.addWidget(delete)
        cv.addLayout(row)
        bf = QFormLayout()
        bf.addRow("Brush radius", self.brush)
        bf.addRow("Left button", self.tool)
        cv.addLayout(bf)
        cv.addWidget(clear)
        hint = QLabel(
            "Tick 'Fibre' for the fibres' class: a click at a fibre's centre marks it and "
            "paints a disk of the fibre diameter (right click removes it). Drag to paint with "
            "the brush (right drag erases) · wheel: zoom · middle: pan"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray")
        cv.addWidget(hint)

        # cross-sections at the peaks of the fibre probability
        self.z_average = self._spin(
            0, 50, 2, "Average the fibre probability over this many slices on each side"
        )
        self.peak_threshold = self._probability_spin(
            PEAK_THRESHOLD, "Smallest fibre probability of a peak: one cross-section each"
        )
        self.body_threshold = self._probability_spin(
            BODY_THRESHOLD,
            "Smallest fibre probability of a pixel of a cross-section (at most the peak's)",
        )
        self.split_distance = self._spin(
            1, 500, 3, "Smallest distance between two peaks [pixels]; about a fibre radius"
        )
        self.preview_objects = QCheckBox("Preview cross-sections")
        self.preview_objects.setToolTip(
            "Show the slice's cross-sections (without the averaging over slices)"
        )
        self.peak_threshold.valueChanged.connect(self._thresholds_changed)
        self.body_threshold.valueChanged.connect(self._thresholds_changed)
        self.split_distance.valueChanged.connect(self._fibre_size_changed)
        self.preview_objects.toggled.connect(self._update_segmentation)
        self.split_box = QGroupBox("Cross-sections (at the peaks of the fibre probability)")
        sf = QFormLayout(self.split_box)
        sf.addRow("Average over ± [slices]", self.z_average)
        sf.addRow("Peak threshold", self.peak_threshold)
        sf.addRow("Body threshold", self.body_threshold)
        sf.addRow("Min distance [px]", self.split_distance)
        sf.addRow(self.preview_objects)

        # display
        self.show_seg = QCheckBox("Show segmentation")
        self.show_seg.setChecked(True)
        self.show_seg.toggled.connect(self._display_changed)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(50)
        self.opacity.valueChanged.connect(self._display_changed)
        self.stroke_opacity = QSlider(Qt.Orientation.Horizontal)
        self.stroke_opacity.setRange(0, 100)
        self.stroke_opacity.setValue(50)
        self.stroke_opacity.valueChanged.connect(self._display_changed)
        display_box = QGroupBox("Display")
        df = QFormLayout(display_box)
        df.addRow(self.show_seg)
        df.addRow("Segmentation", self.opacity)
        df.addRow("Strokes", self.stroke_opacity)

        # apply
        self.apply_button = QPushButton("Apply to region")
        self.apply_button.clicked.connect(self.apply)

        left = QVBoxLayout(self.controls)
        left.addWidget(model_box)
        left.addWidget(class_box, 1)
        left.addWidget(self.split_box)
        left.addWidget(display_box)
        left.addWidget(self.apply_button)
        self._assemble(self.canvas)
        self._fibre_size_changed()
        self._sync_classes()
        self.refresh_rois()

    # --- region ---------------------------------------------------------------------------

    def _region_reset(self) -> None:
        self._keep_shown_region()
        self.segmenter, self._model_key = None, None
        self.annotations = {}
        self.centre_points = {}

    def _region_loaded(self) -> None:
        """Bring back the annotations kept for this region and plane."""
        self._loaded = None if self.stack is None else (self.roi.name, self.axis)
        kept = self.library.pop(self._loaded, None) if self._loaded else None
        fits = kept is not None and all(
            k < self.stack.shape[0] and item.annotation.shape == self.stack.shape[1:]
            for k, item in kept.items()
        )
        if kept and not fits:  # the region was changed: its old slices still teach
            name, axis = self._loaded
            self.library[(f"{name} (before it changed)", axis)] = kept
            return
        for k, item in (kept or {}).items():
            self.annotations[k] = item.annotation.copy()
            if item.centres:
                self.centre_points[k] = list(item.centres)

    def _keep_shown_region(self) -> None:
        """Put the annotations of the region shown into the library (before leaving it)."""
        if self._loaded is None or self.stack is None:
            return
        kept = {
            k: _Kept(
                np.array(self.stack[k]), np.array(self.slice_mask(k)), a.copy(),
                list(self.centre_points.get(k, [])),
            )
            for k, a in self.annotations.items()
        }  # fmt: skip
        if kept:
            self.library[self._loaded] = kept
        else:
            self.library.pop(self._loaded, None)
        self._loaded = None

    def reset(self) -> None:
        """Forget the region, the work on it and the other regions' (the volume changed)."""
        self._loaded = None
        self.library = {}
        super().reset()

    def forget_other_regions(self) -> None:
        """Drop the annotations kept from the other regions."""
        self.library = {}
        self._relearn()
        self._enable()

    def borrowed(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """The other regions' annotated slices the model learns from too, ``(grey, mask,
        training labels)``; none unless "Learn from the other regions" is ticked."""
        if not self.borrow.isChecked():
            return []
        return [
            (item.grey, item.mask, self._training_labels(item.annotation, item.centres, item.mask))
            for slices in self.library.values()
            for item in slices.values()
        ]

    def _borrowed_slices(self) -> int:
        return sum(len(v) for v in self.library.values()) if self.borrow.isChecked() else 0

    def _learn(self, n_classes: bool = False) -> None:
        """Give the model every annotation: of this region and, borrowed, of the others."""
        if self.segmenter is None:
            return
        if n_classes:
            self.segmenter.set_annotations(self.training(), n_classes=self.n_labels)
        else:
            self.segmenter.set_annotations(self.training())
        self.segmenter.set_examples(self.borrowed())

    # --- model --------------------------------------------------------------------------

    def settings(self) -> Settings:
        """The model settings in the form (raises ValueError on bad scales)."""
        sigmas = tuple(
            float(v) for v in self.sigmas.text().replace(";", ",").split(",") if v.strip()
        )
        if not sigmas or min(sigmas) <= 0:
            raise ValueError("the feature scales σ must be positive numbers, e.g. 1, 2, 4")
        patch = self.patch.value() | 1  # odd
        return Settings(
            sigmas=sigmas,
            branching=self.branching.value(),
            layers=self.layers.value(),
            patch_size=patch,
            training_samples=self.samples.value(),
            workers=_WORKERS,
        )

    def _show_model(self) -> None:
        self._enable()

    def _show_model_text(self) -> None:
        if self.stack is None:
            self.model_info.setText("Choose a region (Analysis → Regions of interest).")
        elif self.segmenter is None:
            self.model_info.setText("Not built: draw on a slice and build the model.")
        else:
            try:
                stale = self._model_key != (self.roi, self.axis, self.settings())
            except ValueError:
                stale = True
            n = int((~self.segmenter.tree.split).sum())
            text = f"Ready: {n} dictionary leaves."
            self.model_info.setText(text + (" Settings changed: build again." if stale else ""))
        others = self._borrowed_slices()
        if others:
            names = sorted({name for name, _ in self.library})
            self.model_info.setText(
                self.model_info.text()
                + f" Also learns from {others} slice{'s' if others > 1 else ''} annotated in "
                + ", ".join(names) + "."
            )

    def _enable(self) -> None:
        self._show_model_text()
        running = self._thread is not None
        self.controls.setEnabled(not running)
        self.canvas.editable = not running and self.stack is not None
        self.build_button.setEnabled(not running and self.stack is not None)
        self.apply_button.setEnabled(
            not running
            and self.segmenter is not None
            and bool(self.annotated() or self._borrowed_slices())
        )
        self.forget_button.setEnabled(not running and bool(self.library))
        self.delete_class_button.setEnabled(len(self.classes) > 1)

    def build(self) -> None:
        """Learn the features and the k-means tree of the region (in a thread)."""
        if self.stack is None:
            return
        try:
            settings = self.settings()
        except ValueError as exc:
            QMessageBox.warning(self, "InSegt", str(exc))
            return
        stack, mask, n = self.stack, self.mask, self.n_labels
        key = (self.roi, self.axis, settings)

        def compute(progress):
            return Segmenter(stack, n, mask, settings)

        def done(segmenter):
            self.segmenter, self._model_key = segmenter, key
            self._learn(n_classes=True)
            self._update_segmentation()
            self._show_model()

        self._run(compute, done, "Building the model")

    # --- classes ------------------------------------------------------------------------

    @property
    def n_labels(self) -> int:
        """Labels the model learns: the classes and the hidden centre class."""
        return len(self.classes) + 1

    @property
    def centre_label(self) -> int:
        """The hidden class the marked centres are learnt as."""
        return len(self.classes) + 1

    def fibre_labels(self) -> list[int]:
        """The labels of the classes ticked 'Fibre'."""
        return [k for k, (_, _, fibre) in enumerate(self.classes, start=1) if fibre]

    def _sync_classes(self, select: int | None = None) -> None:
        current = self.class_list.indexOfTopLevelItem(self.class_list.currentItem())
        self.class_list.blockSignals(True)
        self.class_list.clear()
        for name, color, fibre in self.classes:
            item = QTreeWidgetItem(["", name, "Fibre"])
            item.setIcon(0, swatch(color))
            item.setFlags(
                item.flags() | Qt.ItemFlag.ItemIsEditable | Qt.ItemFlag.ItemIsUserCheckable
            )
            item.setCheckState(2, Qt.CheckState.Checked if fibre else Qt.CheckState.Unchecked)
            item.setToolTip(2, "A click with this class marks a fibre: its centre and a disk")
            self.class_list.addTopLevelItem(item)
        row = select if select is not None else current
        row = min(max(row, 0), len(self.classes) - 1)
        self.class_list.setCurrentItem(self.class_list.topLevelItem(row))
        self.class_list.blockSignals(False)
        self.canvas.set_colors([c for _, c, _ in self.classes])
        self._fibres_changed()
        self._class_selected()
        self._enable()

    def _fibres_changed(self) -> None:
        self.canvas.fibre_labels = set(self.fibre_labels())
        self.split_box.setEnabled(bool(self.fibre_labels()))
        self._show_tool()

    def _class_selected(self) -> None:
        i = self.class_list.indexOfTopLevelItem(self.class_list.currentItem())
        self.canvas.label = max(i, 0) + 1
        self._show_tool()

    def _show_tool(self) -> None:
        """Say what the left button does."""
        if not hasattr(self, "tool"):
            return
        c = self.canvas
        name = self.classes[c.label - 1][0] if 0 < c.label <= len(self.classes) else ""
        brush = f"drag paints {name} ({self.brush.value()} px)"
        if c.label in c.fibre_labels:
            d = 2 * c.fibre_radius
            self.tool.setText(f"Click marks a fibre (⌀ {d:g} px); {brush}")
            c.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.tool.setText(brush[0].upper() + brush[1:])
            c.viewport().unsetCursor()

    @staticmethod
    def _probability_spin(value: float, tip: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(0.01, 0.99)
        spin.setDecimals(2)
        spin.setSingleStep(0.05)
        spin.setValue(value)
        spin.setToolTip(tip)
        return spin

    def _thresholds_changed(self) -> None:
        """Keep the body threshold at most the peak's, then preview."""
        if self.body_threshold.value() > self.peak_threshold.value():
            self.body_threshold.blockSignals(True)
            self.body_threshold.setValue(self.peak_threshold.value())
            self.body_threshold.blockSignals(False)
        self._update_segmentation()

    def probability_labels(self) -> list[int]:
        """The labels whose probability is the fibres': the classes ticked 'Fibre' and
        the hidden centre class (a marked centre is fibre too)."""
        return [*self.fibre_labels(), self.centre_label]

    def fibre_diameter(self) -> float:
        """The diameter a click paints: the fibre diameter, else twice the split distance."""
        d = self.diameter.value()
        return d if d > 0 else 2.0 * self.split_distance.value()

    def _fibre_size_changed(self) -> None:
        self.canvas.fibre_radius = self.fibre_diameter() / 2
        self._show_tool()
        self._relearn()

    def _diameter_changed(self) -> None:
        d = self.diameter.value()
        if d > 0:
            self.sigmas.setText(", ".join(f"{max(0.5, f * d):.2g}" for f in (0.1, 0.2, 0.3)))
            self.patch.setValue(max(3, int(round(0.9 * d)) | 1))
            self.split_distance.blockSignals(True)
            self.split_distance.setValue(max(1, int(round(d / 2))))
            self.split_distance.blockSignals(False)
        self._fibre_size_changed()

    def _class_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        if column != 0:
            return
        i = self.class_list.indexOfTopLevelItem(item)
        name, color, _ = self.classes[i]
        chosen = QColorDialog.getColor(QColor(color), self, f"Colour of {name}")
        if chosen.isValid():
            self.classes[i][1] = chosen.name()
            self._sync_classes()

    def _class_edited(self, item: QTreeWidgetItem, column: int) -> None:
        i = self.class_list.indexOfTopLevelItem(item)
        if column == 2:
            fibre = item.checkState(2) == Qt.CheckState.Checked
            if fibre != self.classes[i][2]:
                self.classes[i][2] = fibre
                self._fibres_changed()
                self._drop_stray_centres()
                self._relearn()
                self._show_slice()
            return
        name = item.text(1).strip()
        if name and name not in (n for j, (n, *_) in enumerate(self.classes) if j != i):
            self.classes[i][0] = name
        else:  # empty or taken: put the old name back
            self.class_list.blockSignals(True)
            item.setText(1, self.classes[i][0])
            self.class_list.blockSignals(False)

    def add_class(self) -> None:
        if len(self.classes) >= 254:  # and the hidden centre class
            return
        names = {n for n, *_ in self.classes}
        k = len(self.classes) + 1
        while f"Class {k}" in names:
            k += 1
        self.classes.append([f"Class {k}", PALETTE[len(self.classes) % len(PALETTE)], False])
        self._classes_changed(select=len(self.classes) - 1)

    def delete_class(self) -> None:
        if len(self.classes) <= 1:
            return
        i = self.class_list.indexOfTopLevelItem(self.class_list.currentItem())
        label = i + 1
        name = self.classes[i][0]
        used = any((a == label).any() for a in self.annotations.values()) or any(
            (item.annotation == label).any() for v in self.library.values() for item in v.values()
        )
        if used and (
            QMessageBox.question(self, "InSegt", f"Erase the strokes of {name} and delete it?")
            != QMessageBox.StandardButton.Yes
        ):
            return
        del self.classes[i]
        for k, a in list(self.annotations.items()):
            a[a == label] = 0
            a[a > label] -= 1
            if not a.any():
                del self.annotations[k]
        for key, slices in list(self.library.items()):
            for k, item in list(slices.items()):
                a = item.annotation
                a[a == label] = 0
                a[a > label] -= 1
                if not a.any():
                    del slices[k]
            if not slices:
                del self.library[key]
        self._drop_stray_centres()
        self._classes_changed(select=i)

    def _classes_changed(self, select: int | None = None) -> None:
        self._learn(n_classes=True)
        self._sync_classes(select)
        self._show_slice()

    # --- marked fibres --------------------------------------------------------------------

    def _drop_stray_centres(self, k: int | None = None) -> None:
        """Forget the centres (of slice ``k``, or all) no longer on a fibre class."""
        fibres = self.fibre_labels()
        for j in [k] if k is not None else list(self.centre_points):
            points = self.centre_points.get(j)
            if not points:
                continue
            a = self.annotations.get(j)
            if a is None:
                points.clear()
                continue
            h, w = a.shape
            keep = [
                (r, c) for r, c in points if a[min(int(r), h - 1), min(int(c), w - 1)] in fibres
            ]
            points[:] = keep
        self.canvas._draw_centres()

    def annotated(self) -> list[int]:
        """Slices with an annotation (strokes or marked fibres)."""
        return sorted(self.annotations)

    def training_labels(self, k: int) -> np.ndarray:
        """The labels slice ``k`` is learnt from: its annotation, with a disk of the hidden
        centre class (radius 0.2 d) at each marked fibre, inside the fibre."""
        labels = self.annotations.get(k)
        labels = np.zeros(self.stack.shape[1:], np.uint8) if labels is None else labels
        return self._training_labels(labels, self.centre_points.get(k), self.slice_mask(k))

    def _training_labels(self, annotation, points, mask) -> np.ndarray:
        """``annotation`` with a disk of the hidden centre class at each of ``points``."""
        labels = annotation.copy()
        if not points:
            return labels
        fibre = np.isin(labels, self.fibre_labels()) & mask
        h, w = labels.shape
        rad = max(1.0, 0.2 * self.fibre_diameter())
        for r, c in points:
            r0, r1 = max(0, int(r - rad)), min(h, int(r + rad) + 1)
            c0, c1 = max(0, int(c - rad)), min(w, int(c + rad) + 1)
            rr = np.arange(r0, r1)[:, None] + 0.5 - r
            cc = np.arange(c0, c1)[None, :] + 0.5 - c
            disk = (rr * rr + cc * cc <= rad * rad) & fibre[r0:r1, c0:c1]
            labels[r0:r1, c0:c1][disk] = self.centre_label
        return labels

    def training(self) -> dict[int, np.ndarray]:
        """The labels of every annotated slice (:meth:`training_labels`)."""
        return {k: self.training_labels(k) for k in self.annotated()}

    def _relearn(self) -> None:
        if getattr(self, "segmenter", None) is not None:
            self._learn()
            self._update_segmentation()
        if hasattr(self, "model_info"):
            self._enable()

    def shown_labels(self, labels: np.ndarray) -> np.ndarray:
        """``labels`` with the hidden centre class given to the nearest fibre class (in
        place); ``labels`` is one slice or a stack of them."""
        hidden = labels == self.centre_label
        if not hidden.any():
            return labels
        fibres = self.fibre_labels()
        if len(fibres) <= 1:
            labels[hidden] = fibres[0] if fibres else 0
            return labels
        for k in range(labels.shape[0]) if labels.ndim == 3 else [None]:
            lab = labels if k is None else labels[k]
            h = lab == self.centre_label
            if not h.any():
                continue
            body = np.isin(lab, fibres)
            if not body.any():
                lab[h] = fibres[0]
                continue
            _, (ri, ci) = ndimage.distance_transform_edt(~body, return_indices=True)
            lab[h] = lab[ri[h], ci[h]]
        return labels

    # --- slices and strokes -------------------------------------------------------------

    def _show_slice(self, fit: bool = False) -> None:
        if self.stack is None:
            self._shown = None
            self.canvas.clear()
            self._slice_text()
            return
        k = self.slider.value()
        annotation = self.annotations.get(k)
        if annotation is None:
            annotation = np.zeros(self.stack.shape[1:], np.uint8)
        self._shown = (k, annotation)
        self.canvas.show_slice(self._grey(k), self.slice_mask(k), annotation, fit=fit)
        self.canvas.set_centres(self.centre_points.setdefault(k, []))
        self._update_segmentation()
        self._slice_text()

    def _slice_text(self, extra: str = "") -> None:
        if self.stack is None:
            super()._slice_text()
            return
        start = self.roi.bounds(self.state.shape)[self.axis].start
        marks = ", ".join(str(start + i) for i in self.annotated()) or "none"
        k = self.slider.value()
        here = len(self.centre_points.get(k, []))
        total = sum(len(p) for p in self.centre_points.values())
        super()._slice_text(f"annotated: {marks}; fibres marked: {here} here, {total} in all")

    def _update_segmentation(self) -> None:
        if not hasattr(self, "canvas"):
            return  # still being built
        if self.segmenter is None or self.stack is None:
            self.canvas.set_segmentation(None)
            self.canvas.set_objects(None)
            return
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            k = self.slider.value()
            prob = self.segmenter.probabilities(k)
            labels = (np.argmax(prob, axis=-1) + 1).astype(np.uint8)
            labels[prob.max(axis=-1) <= 0] = 0
            self.shown_labels(labels)
            if self.preview_objects.isChecked() and self.fibre_labels():
                fibre = prob[..., [k - 1 for k in self.probability_labels()]].sum(axis=-1)
                self.canvas.set_segmentation(None)
                self.canvas.set_objects(self.split_slice(fibre))
            else:
                self.canvas.set_objects(None)
                self.canvas.set_segmentation(labels)
        finally:
            QApplication.restoreOverrideCursor()

    def split_slice(self, fibre_prob: np.ndarray) -> np.ndarray:
        """Cross-sections of one slice: one at each peak of the fibre probability."""
        return split_at_peaks(
            np.clip(fibre_prob, 0.0, 1.0),
            self.split_distance.value(),
            self.peak_threshold.value(),
            self.body_threshold.value(),
        )

    def _stroke_finished(self) -> None:
        if self._shown is None:
            return
        k, annotation = self._shown
        if annotation.any():
            self.annotations[k] = annotation
        else:
            self.annotations.pop(k, None)
        self._drop_stray_centres(k)
        if self.segmenter is not None:
            self.segmenter.annotate(k, self.training_labels(k))
            self._update_segmentation()
        self._slice_text()
        self._enable()

    def clear_slice(self) -> None:
        if self._shown is None:
            return
        _, annotation = self._shown
        annotation[:] = 0
        self.canvas._draw_annotation()
        self._stroke_finished()

    def _display_changed(self) -> None:
        self.canvas.show_segmentation = self.show_seg.isChecked()
        self.canvas.opacity = self.opacity.value() / 100.0
        self.canvas.stroke_opacity = self.stroke_opacity.value() / 100.0
        self.canvas._draw_annotation()
        self.canvas._draw_segmentation()
        if self.preview_objects.isChecked():
            self._update_segmentation()

    # --- runs ---------------------------------------------------------------------------

    def run_inputs(self) -> dict[str, np.ndarray]:
        """The annotations, kept with the results so the run can be edited: the annotated
        slices (indices in the region's slices), their annotations ``(m, H, W)`` uint8 and
        the marked fibre centres ``(p, 3)`` (slice, row, column). With the other regions'
        annotations learnt too, those as well (``borrowed_*``: per slice its region and
        plane, slice index, and grey values, mask and strokes padded to one size; centres
        ``(q, 3)`` (example, row, column))."""
        ks = self.annotated()
        h, w = self.stack.shape[1:]
        centres = [(k, r, c) for k in ks for r, c in self.centre_points.get(k, [])]
        out = {
            "slices": np.array(ks, np.int32),
            "annotations": np.array([self.annotations[k] for k in ks], np.uint8).reshape(
                len(ks), h, w
            ),
            "centres": np.array(centres, np.float64).reshape(-1, 3),
        }
        items = [
            (key, k, item)
            for key, slices in (self.library.items() if self.borrow.isChecked() else [])
            for k, item in slices.items()
        ]
        if items:
            hh = max(item.grey.shape[0] for *_, item in items)
            ww = max(item.grey.shape[1] for *_, item in items)
            grey = np.zeros((len(items), hh, ww), items[0][2].grey.dtype)
            mask = np.zeros((len(items), hh, ww), bool)
            ann = np.zeros((len(items), hh, ww), np.uint8)
            for j, (_, _, item) in enumerate(items):
                gh, gw = item.grey.shape
                grey[j, :gh, :gw], mask[j, :gh, :gw], ann[j, :gh, :gw] = (
                    item.grey, item.mask, item.annotation,
                )  # fmt: skip
            out.update({
                "borrowed_regions": np.array([key[0] for key, _, _ in items], np.str_),
                "borrowed_axes": np.array([key[1] for key, _, _ in items], np.int32),
                "borrowed_slices": np.array([k for _, k, _ in items], np.int32),
                "borrowed_shapes": np.array([item.grey.shape for *_, item in items], np.int32),
                "borrowed_grey": grey,
                "borrowed_masks": mask,
                "borrowed_annotations": ann,
                "borrowed_centres": np.array(
                    [(j, r, c) for j, (*_, item) in enumerate(items) for r, c in item.centres],
                    np.float64,
                ).reshape(-1, 3),
            })  # fmt: skip
        return out

    def _restore_borrowed(self, inputs) -> None:
        """The other regions' annotations a run learnt from, back into the library."""
        self.library = {}
        if "borrowed_grey" not in inputs:
            return
        centres: dict[int, list] = {}
        for j, r, c in inputs["borrowed_centres"]:
            centres.setdefault(int(j), []).append((float(r), float(c)))
        for j, (name, axis, k, (gh, gw)) in enumerate(zip(
            inputs["borrowed_regions"], inputs["borrowed_axes"], inputs["borrowed_slices"],
            inputs["borrowed_shapes"], strict=True,
        )):  # fmt: skip
            key = (str(name), int(axis))
            if key == self._loaded:
                continue
            self.library.setdefault(key, {})[int(k)] = _Kept(
                np.array(inputs["borrowed_grey"][j, :gh, :gw]),
                np.array(inputs["borrowed_masks"][j, :gh, :gw], bool),
                np.array(inputs["borrowed_annotations"][j, :gh, :gw], np.uint8),
                centres.get(j, []),
            )

    def _restore_run(self, layer) -> str:
        note = self._select_run_region(layer)
        p = layer.params
        names = list(p.get("classes") or getattr(layer, "classes", []))
        if names:
            colors = p.get("colors") or getattr(layer, "colors", None)
            colors = colors or [PALETTE[i % len(PALETTE)] for i in range(len(names))]
            fibre = p.get("fibre") or [n.lower().startswith("fib") for n in names]
            self.classes = [[n, c, bool(f)] for n, c, f in zip(names, colors, fibre, strict=True)]
            self._sync_classes(select=0)
        if p.get("diameter") is not None:
            self.diameter.setValue(float(p["diameter"]))  # first: it sets the scales below
        self.sigmas.setText(", ".join(f"{v:g}" for v in p.get("sigmas", ())))
        for spin, key in (
            (self.branching, "branching"),
            (self.layers, "layers"),
            (self.patch, "patch_size"),
            (self.samples, "training_samples"),
            (self.z_average, "z_average"),
            (self.split_distance, "min_distance"),
        ):
            if p.get(key) is not None:
                spin.setValue(int(p[key]))
        # a run before the peaks (split at the marked centres, "centre_threshold") keeps
        # the defaults here
        self.peak_threshold.setValue(float(p.get("peak_threshold", PEAK_THRESHOLD)))
        self.body_threshold.setValue(float(p.get("body_threshold", BODY_THRESHOLD)))
        inputs = getattr(layer, "inputs", None)
        if self.stack is None:
            return note
        if not inputs:
            return (note + " " if note else "") + "Its annotations were not kept: draw again."
        if note:
            return note + " Its annotations are not restored."
        self._restore_borrowed(inputs)
        self.borrow.setChecked(True)
        self.annotations, self.centre_points = {}, {}  # the run's, not those kept here
        for k, a in zip(inputs["slices"], inputs["annotations"], strict=True):
            self.annotations[int(k)] = np.array(a, np.uint8)
        for k, r, c in inputs["centres"]:
            self.centre_points.setdefault(int(k), []).append((float(r), float(c)))
        if self.annotated():
            self.slider.setValue(self.annotated()[0])
        self._show_slice()
        self._enable()
        if self.annotated() or self._borrowed_slices():
            self.build()
        return ""

    # --- runs: one per region and plane, overwritten -----------------------------------

    def edit(self, layer) -> str:
        """Results → Edit: bring the run of ``layer`` back (its annotations and settings).
        There is no editing mode: applying overwrites the result of the region and plane
        shown, whichever it is (:meth:`_tags`)."""
        self.stop_editing()
        return self._restore_run(layer)

    def _tags(self, tool: str) -> dict:
        """The run of the InSegt result already made on this region and plane, so the new
        one overwrites it; else a new run."""
        name, plane = self.roi.name, AXES[self.axis]
        run = next(
            (
                r.params["run"]
                for r in self.state.results
                if r.params.get("tool") == tool
                and r.region == name
                and r.params.get("axis", "z") == plane
                and r.params.get("run") is not None
            ),
            None,
        )
        return {"tool": tool, "run": run or new_run()}

    # --- apply --------------------------------------------------------------------------

    def apply(self) -> None:
        """Segment every slice of the region (in a thread), then emit ``resultReady``: the
        classes, and with a class ticked 'Fibre' the cross-sections, one at each peak of
        the fibre probability."""
        seg, roi, axis = self.segmenter, self.roi, self.axis
        if seg is None or not (self.annotated() or self._borrowed_slices()):
            return
        shape = self.state.shape
        classes = [list(c) for c in self.classes]
        names = [n for n, *_ in classes]
        start = roi.bounds(shape)[axis].start
        s = seg.settings
        params = {
            "axis": AXES[axis],
            "annotated": [start + i for i in self.annotated()],
            "fibres_marked": sum(len(p) for p in self.centre_points.values())
            + sum(
                len(item.centres)
                for v in (self.library.values() if self.borrow.isChecked() else [])
                for item in v.values()
            ),
            "learnt_from_regions": sorted({n for n, _ in self.library})
            if self._borrowed_slices()
            else [],
            "borrowed_slices": self._borrowed_slices(),
            "sigmas": list(s.sigmas),
            "branching": s.branching,
            "layers": s.layers,
            "patch_size": s.patch_size,
            "training_samples": s.training_samples,
            "classes": names,
            "colors": [c for _, c, _ in classes],
            "fibre": [bool(f) for *_, f in classes],
            "diameter": self.diameter.value(),
            "z_average": self.z_average.value(),
            "peak_threshold": self.peak_threshold.value(),
            "body_threshold": self.body_threshold.value(),
            "min_distance": self.split_distance.value(),
        }
        color = self._region_color()
        fibres = self.fibre_labels()
        tags = {**self._tags("insegt"), "parts": 2 if fibres else 1}
        inputs = self.run_inputs()
        which = self.probability_labels()
        z_avg = self.z_average.value()
        peak, body = self.peak_threshold.value(), self.body_threshold.value()
        distance = self.split_distance.value()
        shown = self.shown_labels

        def compute(progress):
            if not fibres:
                labels = shown(seg.segment_all(progress=progress))
                return np.ascontiguousarray(np.moveaxis(labels, 0, axis)), None
            n = seg.n_slices
            labels, prob = seg.segment_all(lambda d, _: progress(d, 2 * n), which)
            shown(labels)
            objects = np.zeros(labels.shape, np.int32)
            offset = 0
            for k in range(n):
                k0, k1 = max(0, k - z_avg), min(n, k + z_avg + 1)
                p = prob[k0:k1].mean(axis=0, dtype=np.float32) / 255.0
                lab = split_at_peaks(p, distance, peak, body)
                objects[k] = np.where(lab > 0, lab + offset, 0)
                offset += int(lab.max())
                progress(n + k + 1, 2 * n)
            return (
                np.ascontiguousarray(np.moveaxis(labels, 0, axis)),
                np.ascontiguousarray(np.moveaxis(objects, 0, axis)),
            )

        def done(result):
            labels, objects = result
            layer = LabelLayer(
                name=f"InSegt · {roi.name}",
                region=roi.name,
                params={**params, **tags, "part": 0},
                bounds=roi.bounds(shape),
                labels=labels,
                classes=names,
                colors=[c for _, c, _ in classes],
                color=color,
                inputs=inputs,
            )
            self.resultReady.emit(layer)
            if objects is None:
                return
            names_ = " and ".join(names[k - 1] for k in fibres)
            summary = (
                f"InSegt, 2D in slices along {AXES[axis]}: {names_} at the peaks of their "
                f"probability (averaged over ±{z_avg} slices, peak {peak:g}, body {body:g}, "
                f"min distance {distance} px)"
            )
            self.resultReady.emit(
                ObjectLayer(
                    name=f"InSegt cross-sections · {roi.name}",
                    region=roi.name,
                    params={
                        **params,
                        **tags,
                        "part": 1,
                        "fibre_classes": [names[k - 1] for k in fibres],
                    },
                    bounds=roi.bounds(shape),
                    labels=objects,
                    summary=summary,
                    color=color,
                    inputs=inputs,
                )
            )

        self._run(compute, done, "Segmenting the region", stoppable=True)
