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
"""

from __future__ import annotations

import os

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
from inspection.gui.state import AXES, ViewerState
from inspection.plugin.insegt.segmenter import Segmenter, Settings
from inspection.segmentation import split_by_probability

__all__ = ["AnnotationCanvas", "InSegtWindow"]

_WORKERS = min(8, os.cpu_count() or 1)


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
        self.objects_item = self.add_layer()  # cross-sections split at the centres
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
    label ``len(classes) + 1``, a disk of 0.2 diameter inside each fibre, whose probability
    splits the touching fibres into cross-sections. In the segmentation it is shown as the
    fibre class around it.
    """

    def __init__(self, state: ViewerState, parent: QWidget | None = None):
        super().__init__(state, "InSegt", parent)
        self.segmenter: Segmenter | None = None
        self._model_key = None  # (roi, axis, settings) the segmenter was built for
        self.annotations: dict[int, np.ndarray] = {}  # brush strokes per slice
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

        # cross-sections split at the centres
        self.z_average = self._spin(
            0, 50, 2, "Average the centre probability over this many slices on each side"
        )
        self.centre_threshold = QDoubleSpinBox()
        self.centre_threshold.setRange(0.01, 0.99)
        self.centre_threshold.setDecimals(2)
        self.centre_threshold.setSingleStep(0.05)
        self.centre_threshold.setValue(0.3)
        self.centre_threshold.setToolTip("Smallest centre probability of a marker")
        self.split_distance = self._spin(
            1, 500, 3, "Smallest distance between two centres [pixels]; about a fibre radius"
        )
        self.preview_objects = QCheckBox("Preview cross-sections")
        self.preview_objects.setToolTip(
            "Show the slice split at its centres (without the averaging over slices)"
        )
        self.centre_threshold.valueChanged.connect(self._update_segmentation)
        self.split_distance.valueChanged.connect(self._fibre_size_changed)
        self.preview_objects.toggled.connect(self._update_segmentation)
        self.split_box = QGroupBox("Cross-sections (split at the marked centres)")
        sf = QFormLayout(self.split_box)
        sf.addRow("Average over ± [slices]", self.z_average)
        sf.addRow("Centre threshold", self.centre_threshold)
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
        self.segmenter, self._model_key = None, None
        self.annotations = {}
        self.centre_points = {}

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

    def _enable(self) -> None:
        self._show_model_text()
        running = self._thread is not None
        self.controls.setEnabled(not running)
        self.canvas.editable = not running and self.stack is not None
        self.build_button.setEnabled(not running and self.stack is not None)
        self.apply_button.setEnabled(
            not running and self.segmenter is not None and bool(self.annotated())
        )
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
            segmenter.set_annotations(self.training(), n_classes=self.n_labels)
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
        used = any((a == label).any() for a in self.annotations.values())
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
        self._drop_stray_centres()
        self._classes_changed(select=i)

    def _classes_changed(self, select: int | None = None) -> None:
        if self.segmenter is not None:
            self.segmenter.set_annotations(self.training(), n_classes=self.n_labels)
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
        centre class (0.2 diameter) at each marked fibre, inside the fibre."""
        labels = self.annotations.get(k)
        labels = np.zeros(self.stack.shape[1:], np.uint8) if labels is None else labels.copy()
        points = self.centre_points.get(k)
        if not points:
            return labels
        fibre = np.isin(labels, self.fibre_labels()) & self.slice_mask(k)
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
        if getattr(self, "segmenter", None) is not None and any(self.centre_points.values()):
            self.segmenter.set_annotations(self.training())
            self._update_segmentation()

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
            marked = any(self.centre_points.values())
            if self.preview_objects.isChecked() and self.fibre_labels() and marked:
                self.canvas.set_segmentation(None)
                self.canvas.set_objects(self.split_slice(labels, prob[..., self.centre_label - 1]))
            else:
                self.canvas.set_objects(None)
                self.canvas.set_segmentation(labels)
        finally:
            QApplication.restoreOverrideCursor()

    def split_slice(self, labels: np.ndarray, centre_prob: np.ndarray) -> np.ndarray:
        """Cross-sections of one slice: the fibre classes split at the centres."""
        body = np.isin(labels, self.fibre_labels())
        return split_by_probability(
            body, centre_prob, self.split_distance.value(), self.centre_threshold.value()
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
        the marked fibre centres ``(p, 3)`` (slice, row, column)."""
        ks = self.annotated()
        h, w = self.stack.shape[1:]
        centres = [(k, r, c) for k in ks for r, c in self.centre_points.get(k, [])]
        return {
            "slices": np.array(ks, np.int32),
            "annotations": np.array([self.annotations[k] for k in ks], np.uint8).reshape(
                len(ks), h, w
            ),
            "centres": np.array(centres, np.float64).reshape(-1, 3),
        }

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
        if p.get("centre_threshold") is not None:
            self.centre_threshold.setValue(float(p["centre_threshold"]))
        inputs = getattr(layer, "inputs", None)
        if self.stack is None:
            return note
        if not inputs:
            return (note + " " if note else "") + "Its annotations were not kept: draw again."
        if note:
            return note + " Its annotations are not restored."
        for k, a in zip(inputs["slices"], inputs["annotations"], strict=True):
            self.annotations[int(k)] = np.array(a, np.uint8)
        for k, r, c in inputs["centres"]:
            self.centre_points.setdefault(int(k), []).append((float(r), float(c)))
        if self.annotated():
            self.slider.setValue(self.annotated()[0])
        self._show_slice()
        self._enable()
        if self.annotated():
            self.build()
        return ""

    # --- apply --------------------------------------------------------------------------

    def apply(self) -> None:
        """Segment every slice of the region (in a thread), then emit ``resultReady``: the
        classes, and with marked fibres the cross-sections split at their centres."""
        seg, roi, axis = self.segmenter, self.roi, self.axis
        if seg is None or not self.annotated():
            return
        shape = self.state.shape
        classes = [list(c) for c in self.classes]
        names = [n for n, *_ in classes]
        start = roi.bounds(shape)[axis].start
        s = seg.settings
        params = {
            "axis": AXES[axis],
            "annotated": [start + i for i in self.annotated()],
            "fibres_marked": sum(len(p) for p in self.centre_points.values()),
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
            "centre_threshold": self.centre_threshold.value(),
            "min_distance": self.split_distance.value(),
        }
        color = self._region_color()
        marked = params["fibres_marked"] > 0
        fibres = self.fibre_labels() if marked else []
        tags = {**self._tags("insegt"), "parts": 2 if fibres else 1}
        inputs = self.run_inputs()
        centre = self.centre_label
        z_avg, threshold = self.z_average.value(), self.centre_threshold.value()
        distance = self.split_distance.value()
        shown = self.shown_labels

        def compute(progress):
            if not fibres:
                labels = shown(seg.segment_all(progress=progress))
                return np.ascontiguousarray(np.moveaxis(labels, 0, axis)), None
            n = seg.n_slices
            labels, prob = seg.segment_all(lambda d, _: progress(d, 2 * n), centre)
            shown(labels)
            objects = np.zeros(labels.shape, np.int32)
            offset = 0
            for k in range(n):
                k0, k1 = max(0, k - z_avg), min(n, k + z_avg + 1)
                p = prob[k0:k1].mean(axis=0, dtype=np.float32) / 255.0
                lab = split_by_probability(np.isin(labels[k], fibres), p, distance, threshold)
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
            body = " and ".join(names[k - 1] for k in fibres)
            summary = (
                f"InSegt, 2D in slices along {AXES[axis]}: {body} split at the maxima of the "
                f"probability of the marked centres (averaged over ±{z_avg} slices, "
                f"threshold {threshold:g}, min distance {distance} px)"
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
