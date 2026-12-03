"""Analysis → InSegt: interactive segmentation of a region, in its own window.

Pick a region; its slices (normal to the region's axis, cropped to its cross-section) are
shown on the right. Name the classes in the list (click a colour to change it,
double-click a name to rename it); the selected class is the brush. Draw on a few slices
with the left button (the right button erases; the wheel zooms, the middle button pans).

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
    QComboBox,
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
    is emitted when a stroke ends. In centre mode (``centre_mode``) the left button adds a
    fibre centre to ``centres`` (a list of ``(row, column)``, drawn as crosses) and the
    right button removes the nearest one; ``centresChanged`` is emitted after each.
    """

    strokeFinished = Signal()
    centresChanged = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.seg_item = self.add_layer()
        self.objects_item = self.add_layer()  # cross-sections split at the centres
        self.ann_item = self.add_layer()
        self.centre_mode = False  # the left button marks fibre centres instead of painting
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
        self.radius = 3
        self.opacity = 0.5  # segmentation overlay
        self.stroke_opacity = 0.5  # annotation strokes, so the image shows through
        self.show_segmentation = True
        self.editable = True
        self.annotation: np.ndarray | None = None
        self.segmentation: np.ndarray | None = None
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
        """The fibre centres of the slice shown (edited in place in centre mode)."""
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

    # --- painting -----------------------------------------------------------------------

    def _stamp(self, r: float, c: float, label: int) -> None:
        a, rad = self.annotation, self.radius
        h, w = a.shape
        r0, r1 = max(0, int(r - rad)), min(h, int(r + rad) + 1)
        c0, c1 = max(0, int(c - rad)), min(w, int(c + rad) + 1)
        if r0 >= r1 or c0 >= c1:
            return
        rr = np.arange(r0, r1)[:, None] + 0.5 - r
        cc = np.arange(c0, c1)[None, :] + 0.5 - c
        disk = (rr * rr + cc * cc <= rad * rad) & self.mask[r0:r1, c0:c1]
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

    def set_objects(self, labels: np.ndarray | None) -> None:
        """Show cross-sections (object labels) in their cycling colours, or nothing."""
        if labels is None:
            self.objects_item.setPixmap(QPixmap())
        else:
            alpha = round(255 * self.opacity)
            self.objects_item.setPixmap(rgba_pixmap(objects_overlay(labels, alpha)))

    def mousePressEvent(self, event) -> None:
        button = event.button()
        if button == Qt.MouseButton.MiddleButton:
            super().mousePressEvent(event)
            return
        if self.annotation is None or not self.editable:
            return
        if self.centre_mode:
            if self.centres is None:
                return
            r, c = self._pixel(event.position().toPoint())
            if button == Qt.MouseButton.LeftButton:
                self.centres.append((r, c))
            elif button == Qt.MouseButton.RightButton and self.centres:
                pts = np.asarray(self.centres)
                d = np.hypot(pts[:, 0] - r, pts[:, 1] - c)
                if d.min() <= 4.0:  # the nearest, if near the click
                    del self.centres[int(np.argmin(d))]
            self._draw_centres()
            self.centresChanged.emit()
            return
        if button in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            self._painting = self.label if button == Qt.MouseButton.LeftButton else 0
            self._last = None
            self._stroke_to(*self._pixel(event.position().toPoint()))

    def mouseMoveEvent(self, event) -> None:
        if self._pan is not None:
            super().mouseMoveEvent(event)
        elif self._painting is not None:
            self._stroke_to(*self._pixel(event.position().toPoint()))

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            super().mouseReleaseEvent(event)
        elif self._painting is not None:
            self._painting, self._last = None, None
            self.strokeFinished.emit()


class InSegtWindow(RegionWindow):
    """The InSegt plugin. ``resultReady(LabelLayer)`` is emitted by "Apply to region";
    call :meth:`refresh_rois` when the regions change and :meth:`reset` when the volume
    does."""

    def __init__(self, state: ViewerState, parent: QWidget | None = None):
        super().__init__(state, "InSegt", parent)
        self.segmenter: Segmenter | None = None
        self._model_key = None  # (roi, axis, settings) the segmenter was built for
        self.annotations: dict[int, np.ndarray] = {}  # brush strokes per slice
        self.centre_points: dict[int, list[tuple[float, float]]] = {}  # marked centres
        self.classes: list[list[str]] = [["Fibre", PALETTE[0]], ["Matrix", PALETTE[1]]]
        self._shown: tuple[int, np.ndarray] | None = None  # slice index, its annotation
        self.canvas = AnnotationCanvas()
        self.canvas.strokeFinished.connect(self._stroke_finished)
        self.canvas.centresChanged.connect(self._centres_changed)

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
            "Fibre diameter [pixels]: sets the feature scales (0.1, 0.2, 0.3 of it), the patch "
            "(about 0.9 of it), the centre dot (0.2) and the split distance (0.5), so the "
            "settings follow the pixel size; 'by hand' leaves them as typed"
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
        self.class_list.itemChanged.connect(self._class_renamed)
        add, delete = QPushButton("Add"), QPushButton("Delete")
        add.clicked.connect(self.add_class)
        delete.clicked.connect(self.delete_class)
        self.delete_class_button = delete
        self.brush = self._spin(1, 100, 3, "Brush radius [pixels]")
        self.brush.valueChanged.connect(lambda r: setattr(self.canvas, "radius", r))
        self.brush.valueChanged.connect(lambda _: self._show_tool())
        self.tool = QLabel()
        self.tool.setToolTip("What the left button does")
        self.centre_class = QComboBox()
        self.centre_class.setToolTip(
            "The class the marked centres are learnt as, and whose probability splits "
            "touching fibres into cross-sections"
        )
        self.centre_class.currentIndexChanged.connect(self._roles_changed)
        self.fibre_class = QComboBox()
        self.fibre_class.setToolTip("The class of the fibres' bodies (with the centres)")
        self.fibre_class.currentIndexChanged.connect(self._roles_changed)
        preset = QPushButton("Centre / Fibre / Matrix")
        preset.setToolTip("Three classes for touching fibres: their centres, bodies, matrix")
        preset.clicked.connect(self.centre_preset)
        clear = QPushButton("Clear slice")
        clear.setToolTip("Erase the annotation of the slice shown")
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
        hint = QLabel("Brush: left draws the selected class · right erases · wheel: zoom · "
                      "middle: pan")  # fmt: skip
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray")
        cv.addWidget(hint)

        # fibre centres: points, apart from the brush
        self.mark_centres = QPushButton("Mark centres")
        self.mark_centres.setCheckable(True)
        self.mark_centres.setToolTip(
            "On: a left click adds a fibre centre (+), a right click removes the nearest; "
            "the brush is off"
        )
        self.mark_centres.toggled.connect(self._centre_mode)
        self.dot = QDoubleSpinBox()
        self.dot.setRange(0.5, 100.0)
        self.dot.setDecimals(1)
        self.dot.setSingleStep(0.5)
        self.dot.setValue(2.0)
        self.dot.setKeyboardTracking(False)
        self.dot.setToolTip("Radius of the disk each centre is learnt as [pixels]")
        self.dot.valueChanged.connect(self._centres_relearn)
        self.centre_count = QLabel()
        clear_centres = QPushButton("Clear centres of slice")
        clear_centres.clicked.connect(self.clear_centres)
        centre_box = QGroupBox("Fibre centres (touching fibres)")
        cb = QFormLayout(centre_box)
        cb.addRow(preset)
        cb.addRow(self.mark_centres)
        cb.addRow("Centre size [px]", self.dot)
        cb.addRow("Centre class", self.centre_class)
        cb.addRow("Fibre class", self.fibre_class)
        cb.addRow(self.centre_count)
        cb.addRow(clear_centres)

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
        for w in (self.centre_threshold, self.split_distance):
            w.valueChanged.connect(self._update_segmentation)
        self.preview_objects.toggled.connect(self._update_segmentation)
        self.split_box = QGroupBox("Cross-sections (split at the centres)")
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
        left.addWidget(centre_box)
        left.addWidget(self.split_box)
        left.addWidget(display_box)
        left.addWidget(self.apply_button)
        self._assemble(self.canvas)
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
        stack, mask, n = self.stack, self.mask, len(self.classes)
        key = (self.roi, self.axis, settings)

        def compute(progress):
            return Segmenter(stack, n, mask, settings)

        def done(segmenter):
            self.segmenter, self._model_key = segmenter, key
            segmenter.set_annotations(self.training(), n_classes=len(self.classes))
            self._update_segmentation()
            self._show_model()

        self._run(compute, done, "Building the model")

    # --- classes ------------------------------------------------------------------------

    def _sync_classes(self, select: int | None = None) -> None:
        current = self.class_list.indexOfTopLevelItem(self.class_list.currentItem())
        self.class_list.blockSignals(True)
        self.class_list.clear()
        centre, fibre = self.centres() if self.centre_class.count() else (None, None)
        for k, (name, color) in enumerate(self.classes, start=1):
            role = "centres" if k == centre else "fibre" if k == fibre else ""
            item = QTreeWidgetItem(["", name, role])
            item.setIcon(0, swatch(color))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
            self.class_list.addTopLevelItem(item)
        row = select if select is not None else current
        row = min(max(row, 0), len(self.classes) - 1)
        self.class_list.setCurrentItem(self.class_list.topLevelItem(row))
        self.class_list.blockSignals(False)
        self.canvas.set_colors([c for _, c in self.classes])
        self._class_selected()
        self._sync_roles()
        self._enable()

    def _class_selected(self) -> None:
        i = self.class_list.indexOfTopLevelItem(self.class_list.currentItem())
        self.canvas.label = max(i, 0) + 1
        self._show_tool()

    def _show_tool(self) -> None:
        """Say what the left button does, and show it with the cursor."""
        if not hasattr(self, "tool"):
            return
        c = self.canvas
        name = self.classes[c.label - 1][0] if 0 < c.label <= len(self.classes) else ""
        if c.centre_mode:
            self.tool.setText("Marks fibre centres (brush off)")
            c.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.tool.setText(f"Paints {name} ({self.brush.value()} px)")
            c.viewport().unsetCursor()

    def _sync_roles(self) -> None:
        """Refill the centre and fibre class lists, keeping the classes chosen by name."""
        names = [n for n, _ in self.classes]
        guesses = ((self.centre_class, ("centre", "center")), (self.fibre_class, ("fib",)))
        for combo, guess in guesses:
            current, chosen = combo.currentText(), combo.count() > 0
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("(none)", None)
            for k, name in enumerate(names, start=1):
                combo.addItem(name, k)
            i = combo.findText(current) if chosen else -1  # "(none)" kept if chosen
            if i < 0:  # first time or gone: the first class whose name says so
                i = next((k for k, n in enumerate(names, 1) if n.lower().startswith(guess)), 0)
            combo.setCurrentIndex(i)
            combo.blockSignals(False)
        self._roles_changed()

    def centres(self) -> tuple[int | None, int | None]:
        """The centre class and the fibre class (labels), None if not chosen."""
        return self.centre_class.currentData(), self.fibre_class.currentData()

    def _roles_changed(self) -> None:
        centre, fibre = self.centres()
        self.split_box.setEnabled(centre is not None)
        for k in range(self.class_list.topLevelItemCount()):  # the role column
            role = "centres" if k + 1 == centre else "fibre" if k + 1 == fibre else ""
            self.class_list.blockSignals(True)
            self.class_list.topLevelItem(k).setText(2, role)
            self.class_list.blockSignals(False)
        self._show_tool()
        if self.segmenter is not None and self.centre_points:
            self.segmenter.set_annotations(self.training())
        self._show_centre_count()
        self._update_segmentation()

    def centre_preset(self) -> None:
        """Classes Centre, Fibre and Matrix (replacing the classes and their strokes)."""
        if self.annotations and (
            QMessageBox.question(self, "InSegt", "Replace the classes? Their strokes are erased.")
            != QMessageBox.StandardButton.Yes
        ):
            return
        self.annotations = {}
        self.classes = [["Centre", "#D55E00"], ["Fibre", PALETTE[0]], ["Matrix", PALETTE[1]]]
        self._classes_changed(select=0)
        self.centre_class.setCurrentIndex(1)  # Centre
        self.fibre_class.setCurrentIndex(2)  # Fibre

    # --- fibre centres --------------------------------------------------------------------

    def _centre_mode(self, on: bool) -> None:
        if on and self.centres()[0] is None:  # a class to learn them as
            names = [n.lower() for n, _ in self.classes]
            if "centre" in names or "center" in names:
                k = names.index("centre" if "centre" in names else "center") + 1
            else:
                self.classes.append(["Centre", "#D55E00"])
                self._classes_changed()
                k = len(self.classes)
            self.centre_class.setCurrentIndex(self.centre_class.findData(k))
        self.canvas.centre_mode = on
        self.mark_centres.setText("Marking centres: click to add, right-click to remove"
                                  if on else "Mark centres")  # fmt: skip
        self._show_tool()

    def annotated(self) -> list[int]:
        """Slices with brush strokes or marked centres."""
        marked = {k for k, pts in self.centre_points.items() if pts}
        return sorted(set(self.annotations) | marked)

    def training_labels(self, k: int) -> np.ndarray:
        """The labels slice ``k`` is learnt from: its strokes, and its centres as small
        disks of the centre class."""
        labels = self.annotations.get(k)
        labels = np.zeros(self.stack.shape[1:], np.uint8) if labels is None else labels.copy()
        centre = self.centres()[0]
        points = self.centre_points.get(k)
        if centre is None or not points:
            return labels
        mask = self.slice_mask(k)
        h, w = labels.shape
        rad = self.dot.value()
        for r, c in points:
            r0, r1 = max(0, int(r - rad)), min(h, int(r + rad) + 1)
            c0, c1 = max(0, int(c - rad)), min(w, int(c + rad) + 1)
            rr = np.arange(r0, r1)[:, None] + 0.5 - r
            cc = np.arange(c0, c1)[None, :] + 0.5 - c
            disk = (rr * rr + cc * cc <= rad * rad) & mask[r0:r1, c0:c1]
            labels[r0:r1, c0:c1][disk] = centre
        return labels

    def training(self) -> dict[int, np.ndarray]:
        """The labels of every annotated slice (:meth:`training_labels`)."""
        return {k: self.training_labels(k) for k in self.annotated()}

    def _centres_changed(self) -> None:
        k = self.slider.value()
        if self.segmenter is not None:
            self.segmenter.annotate(k, self.training_labels(k))
            self._update_segmentation()
        self._show_centre_count()
        self._slice_text()
        self._enable()

    def _centres_relearn(self) -> None:
        if self.segmenter is not None and self.centre_points:
            self.segmenter.set_annotations(self.training())
            self._update_segmentation()

    def _show_centre_count(self) -> None:
        if not hasattr(self, "centre_count"):
            return
        k = self.slider.value()
        here = len(self.centre_points.get(k, []))
        total = sum(len(p) for p in self.centre_points.values())
        text = f"{here} centres on this slice, {total} in all"
        if self.centres()[0] is None and total:
            text += " (no centre class: not learnt)"
        self.centre_count.setText(text)

    def clear_centres(self) -> None:
        k = self.slider.value()
        if self.centre_points.get(k):
            self.centre_points[k].clear()
            self.canvas._draw_centres()
            self._centres_changed()

    def _diameter_changed(self) -> None:
        d = self.diameter.value()
        if d <= 0:
            return
        self.sigmas.setText(", ".join(f"{max(0.5, f * d):.2g}" for f in (0.1, 0.2, 0.3)))
        self.patch.setValue(max(3, int(round(0.9 * d)) | 1))
        self.dot.setValue(max(1.0, round(0.2 * d * 2) / 2))
        self.split_distance.setValue(max(1, int(round(d / 2))))

    def _class_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        if column != 0:
            return
        i = self.class_list.indexOfTopLevelItem(item)
        name, color = self.classes[i]
        chosen = QColorDialog.getColor(QColor(color), self, f"Colour of {name}")
        if chosen.isValid():
            self.classes[i][1] = chosen.name()
            self._sync_classes()

    def _class_renamed(self, item: QTreeWidgetItem, _column: int) -> None:
        i = self.class_list.indexOfTopLevelItem(item)
        name = item.text(1).strip()
        if name and name not in (n for j, (n, _) in enumerate(self.classes) if j != i):
            self.classes[i][0] = name
        else:  # empty or taken: put the old name back
            self.class_list.blockSignals(True)
            item.setText(1, self.classes[i][0])
            self.class_list.blockSignals(False)

    def add_class(self) -> None:
        if len(self.classes) >= 255:
            return
        names = {n for n, _ in self.classes}
        k = len(self.classes) + 1
        while f"Class {k}" in names:
            k += 1
        self.classes.append([f"Class {k}", PALETTE[len(self.classes) % len(PALETTE)]])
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
        if label == self.centres()[0]:
            self.centre_points = {}  # nothing to learn them as any more
        for k, a in list(self.annotations.items()):
            a[a == label] = 0
            a[a > label] -= 1
            if not a.any():
                del self.annotations[k]
        self._classes_changed(select=i)

    def _classes_changed(self, select: int | None = None) -> None:
        if self.segmenter is not None:
            self.segmenter.set_annotations(self.training(), n_classes=len(self.classes))
        self._sync_classes(select)
        self._show_slice()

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
        self._show_centre_count()
        self._slice_text()

    def _slice_text(self, extra: str = "") -> None:
        if self.stack is None:
            super()._slice_text()
            return
        start = self.roi.bounds(self.state.shape)[self.axis].start
        marks = ", ".join(str(start + i) for i in self.annotated()) or "none"
        super()._slice_text(f"annotated: {marks}")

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
            centre, fibre = self.centres()
            if self.preview_objects.isChecked() and centre is not None:
                self.canvas.set_segmentation(None)
                self.canvas.set_objects(self.split_slice(labels, prob[..., centre - 1]))
            else:
                self.canvas.set_objects(None)
                self.canvas.set_segmentation(labels)
        finally:
            QApplication.restoreOverrideCursor()

    def split_slice(self, labels: np.ndarray, centre_prob: np.ndarray) -> np.ndarray:
        """Cross-sections of one slice: the centre and fibre classes split at the centres."""
        centre, fibre = self.centres()
        body = labels == centre
        if fibre is not None:
            body |= labels == fibre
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

    # --- apply --------------------------------------------------------------------------

    def apply(self) -> None:
        """Segment every slice of the region (in a thread), then emit ``resultReady``."""
        seg, roi, axis = self.segmenter, self.roi, self.axis
        if seg is None or not self.annotated():
            return
        shape = self.state.shape
        classes = [list(c) for c in self.classes]
        start = roi.bounds(shape)[axis].start
        s = seg.settings
        params = {
            "axis": AXES[axis],
            "annotated": [start + i for i in self.annotated()],
            "centres": sum(len(p) for p in self.centre_points.values()),
            "sigmas": list(s.sigmas),
            "branching": s.branching,
            "layers": s.layers,
            "patch_size": s.patch_size,
            "training_samples": s.training_samples,
            "classes": [n for n, _ in classes],
        }
        color = self._region_color()
        centre, fibre = self.centres()
        z_avg, threshold = self.z_average.value(), self.centre_threshold.value()
        distance = self.split_distance.value()
        names = [n for n, _ in classes]

        def compute(progress):
            if centre is None:
                labels = seg.segment_all(progress=progress)
                return np.ascontiguousarray(np.moveaxis(labels, 0, axis)), None
            n = seg.n_slices
            labels, prob = seg.segment_all(lambda d, _: progress(d, 2 * n), centre)
            objects = np.zeros(labels.shape, np.int32)
            offset = 0
            for k in range(n):
                k0, k1 = max(0, k - z_avg), min(n, k + z_avg + 1)
                p = prob[k0:k1].mean(axis=0, dtype=np.float32) / 255.0
                body = labels[k] == centre
                if fibre is not None:
                    body |= labels[k] == fibre
                lab = split_by_probability(body, p, distance, threshold)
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
                params=params,
                bounds=roi.bounds(shape),
                labels=labels,
                classes=[n for n, _ in classes],
                colors=[c for _, c in classes],
                color=color,
            )
            self.resultReady.emit(layer)
            if objects is None:
                return
            body = names[centre - 1] + (f" and {names[fibre - 1]}" if fibre else "")
            summary = (
                f"InSegt, 2D in slices along {AXES[axis]}: classes {body} split at the maxima "
                f"of the {names[centre - 1]} probability (averaged over ±{z_avg} slices, "
                f"threshold {threshold:g}, min distance {distance} px)"
            )
            self.resultReady.emit(
                ObjectLayer(
                    name=f"InSegt cross-sections · {roi.name}",
                    region=roi.name,
                    params={
                        **params,
                        "centre_class": names[centre - 1],
                        "fibre_class": names[fibre - 1] if fibre else None,
                        "z_average": z_avg,
                        "centre_threshold": threshold,
                        "min_distance": distance,
                    },
                    bounds=roi.bounds(shape),
                    labels=objects,
                    summary=summary,
                    color=color,
                )
            )

        self._run(compute, done, "Segmenting the region", stoppable=True)
