"""Analysis → UD fibre tracking → Track: continuous fibres along z, from cross-sections to fitted
centre lines, in one window.

The input is a segmentation sliced along z in the Results panel: Otsu's objects, InSegt's
cross-sections, or one class of an InSegt result (split by watershed here). **Run**
tracks and mends the fibres in one go (:func:`~inspection.plugin.ud_fiber_track.pipeline.run`):
tracking, bridging, extending to the ends, filling in from cross-sections without a line,
realigning to an orientation result (if one is chosen), Bézier fitting and removing short
lines. Every setting follows from the fibre diameter; **Advanced** overrides them.

The result is checked on the views: the cross-section shows the fibre centres (green,
magenta where the direction mismatches the orientation), the cross-sections no line
passes (red) and, with a Vf segmentation, the difference of the fibre volume fractions
(red: fibre without lines, blue: more lines than fibre); the longitudinal section shows
the centre lines near the point clicked. **Save as result** adds the fibres to the Results
panel (centre lines, and voxels drawn as disks of the diameter).
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
from PySide6.QtCore import QLineF, QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGraphicsLineItem,
    QGraphicsPathItem,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from scipy import ndimage
from scipy.spatial import cKDTree

from inspection.gui.region_window import (
    SliceCanvas,
    SliceWindow,
    objects_overlay,
    rgba_pixmap,
    swatch,
)
from inspection.gui.results import LabelLayer, ObjectLayer, ResultLayer, describe
from inspection.gui.runs import same_run
from inspection.gui.state import ViewerState
from inspection.plugin.ud_fiber_track.modify import local_vf, mismatch_angles, render, tracks_vf
from inspection.plugin.ud_fiber_track.pipeline import Result, Settings, run
from inspection.plugin.ud_fiber_track.tracking import drift_from_angles
from inspection.segmentation import split_stack

__all__ = ["UdFiberWindow"]

_LONG_HALF_WIDTH = 100  # pixels on each side of the clicked point, longitudinal section
_VF_FULL = 0.3  # |difference| of volume fraction drawn at full colour


class ClickCanvas(SliceCanvas):
    """A canvas that reports left clicks as ``clicked(row, column)`` and, with mouse
    tracking on, the pointer as ``hovered(row, column)``."""

    clicked = Signal(float, float)
    hovered = Signal(float, float)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.mask is not None:
            self.clicked.emit(*self._pixel(event.position().toPoint()))
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        super().mouseMoveEvent(event)
        if self.mask is not None and self._pan is None:
            self.hovered.emit(*self._pixel(event.position().toPoint()))


def section_line(canvas: SliceCanvas) -> QGraphicsLineItem:
    """A dashed white line above the slice: where the other section is."""
    pen = QPen(QColor("#ffffff"))
    pen.setCosmetic(True)
    pen.setWidth(1)
    pen.setStyle(Qt.PenStyle.DashLine)
    item = QGraphicsLineItem()
    item.setPen(pen)
    item.setZValue(100)
    canvas.scene().addItem(item)
    return item


def _dspin(lo: float, hi: float, value: float, decimals: int, tip: str) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setValue(value)
    s.setKeyboardTracking(False)
    s.setToolTip(tip)
    return s


def _marks(canvas: SliceCanvas, color: str, fill: bool = True, width: int = 1):
    """A path item drawn above the slice: filled dots with a dark rim, or lines."""
    item = QGraphicsPathItem()
    pen = QPen(QColor("#101010") if fill else QColor(color))
    pen.setCosmetic(True)
    pen.setWidth(width)
    item.setPen(pen)
    if fill:
        item.setBrush(QBrush(QColor(color)))
    item.setZValue(101)
    canvas.scene().addItem(item)
    return item


def _vf_overlay(diff: np.ndarray, alpha: float) -> np.ndarray:
    """RGBA of a volume-fraction difference: red where positive (fibres missing), blue
    where negative, opaque at ``|diff| >= 0.3``."""
    a = np.clip(np.abs(diff) / _VF_FULL, 0.0, 1.0) * alpha * 255.0
    rgba = np.zeros(diff.shape + (4,), np.uint8)
    rgba[..., 0] = np.where(diff > 0, 230, 40)
    rgba[..., 1] = 40
    rgba[..., 2] = np.where(diff > 0, 40, 230)
    rgba[..., 3] = a.astype(np.uint8)
    return rgba


def _legend() -> QWidget:
    """The colour bar of the volume-fraction difference, with what its ends mean."""
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 2, 0, 2)
    x = np.linspace(-_VF_FULL, _VF_FULL, 240)[None, :].repeat(12, axis=0)
    rgba = _vf_overlay(x, 1.0)
    a = rgba[..., 3:4] / 255.0  # drawn over white, as over a light image
    rgb = (rgba[..., :3] * a + 255.0 * (1 - a)).astype(np.uint8)
    bar = QLabel()
    bar.setPixmap(rgba_pixmap(np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])))
    left = QLabel(f"−{_VF_FULL:g}<br><span style='color:#2828e6'>more lines than fibre</span>")
    right = QLabel(f"+{_VF_FULL:g}<br><span style='color:#e62828'>fibre without lines</span>")
    lay.addWidget(left)
    mid = QVBoxLayout()
    mid.addWidget(bar)
    zero = QLabel("0: balanced")
    zero.setAlignment(Qt.AlignmentFlag.AlignCenter)
    mid.addWidget(zero)
    lay.addLayout(mid)
    lay.addWidget(right)
    lay.addStretch(1)
    w.setToolTip(
        "Vf difference = (fibre-pixel fraction of the Vf segmentation) − (lines × π d²/4 / "
        "window area), both in a square window of 3 diameters around each pixel"
    )
    return w


def _z_sliced(r) -> bool:
    return r.params.get("axis", "z") == "z"


def usable(r) -> bool:
    """Results that can be tracked: z-sliced objects (not tracked fibres) and classes."""
    if isinstance(r, ObjectLayer):
        return not r.params.get("tracked", False) and _z_sliced(r)
    return isinstance(r, LabelLayer) and _z_sliced(r)


class UdFiberWindow(SliceWindow):
    """UD fibre tracking. ``resultReady(ObjectLayer)`` is emitted by Save; call
    :meth:`refresh` when the results change."""

    def __init__(self, state: ViewerState, parent: QWidget | None = None):
        super().__init__(state, "UD fibre tracking", parent)
        self.axis = 0  # z: the fibres' axis, and the slicing axis
        self.layer: LabelLayer | ObjectLayer | None = None  # the cross-sections tracked
        self.objects: np.ndarray | None = None  # (n, H, W) cross-sections, as tracked
        self.result: Result | None = None
        self.stale = False  # the settings changed since the run
        self.angles: np.ndarray | None = None
        self.vf_binary: np.ndarray | None = None
        self.point = (0.0, 0.0)
        self._centroids: dict[int, np.ndarray] = {}
        self._vf_cache: tuple | None = None

        # --- inputs
        self.source = QComboBox()
        self.source.setToolTip(
            "Fibre cross-sections, z slices: Otsu's objects, InSegt's cross-sections, or an "
            "InSegt result (one class, split by watershed)"
        )
        self.source.currentIndexChanged.connect(self._source_changed)
        self.fibre_class = QComboBox()
        self.fibre_class.setToolTip("The class of the fibres (InSegt result)")
        self.fibre_class.currentIndexChanged.connect(self._objects_changed)
        self.orientation = QComboBox()
        self.orientation.setToolTip(
            "An orientation result: the prediction of tracking, the direction of extending "
            "and filling, and the check of the directions. (none): the fibres' own motion"
        )
        self.orientation.currentIndexChanged.connect(self._settings_changed)
        self.vf_source = QComboBox()
        self.vf_source.setToolTip(
            "Optional check: fibre pixels (e.g. Otsu over the same region) whose volume "
            "fraction is compared with the lines'"
        )
        self.vf_source.currentIndexChanged.connect(self._vf_changed)
        self.diameter = _dspin(1.0, 1000.0, 10.0, 1, "Nominal fibre diameter [pixels]")
        self.diameter.valueChanged.connect(self._settings_changed)
        estimate = QPushButton("Estimate")
        estimate.setToolTip(
            "From the spacing of the cross-sections: the median distance to the nearest "
            "neighbour, which is a diameter for touching fibres"
        )
        estimate.clicked.connect(self.estimate_diameter)
        drow = QHBoxLayout()
        drow.addWidget(self.diameter, 1)
        drow.addWidget(estimate)
        self.n_control = self._spin(
            2, 100, 10, "Control points of each fibre's Bézier curve along z (2: straight)"
        )
        self.n_control.valueChanged.connect(self._settings_changed)
        self.enforce = QCheckBox("Enforce connection")
        self.enforce.setToolTip(
            "For fibres known to run through the region: close every end left inside, "
            "joining it to a later start however far, or carrying it on along the "
            "orientation to the boundary. The points added have no cross-section behind "
            "them; they are drawn orange and saved as inferred."
        )
        self.enforce.toggled.connect(self._settings_changed)
        self.source_info = QLabel()
        self.source_info.setWordWrap(True)
        self.source_info.setStyleSheet("color: gray")
        inputs = QGroupBox("Inputs")
        f = QFormLayout(inputs)
        f.addRow("Cross-sections", self.source)
        f.addRow("Fibre class", self.fibre_class)
        f.addRow("Orientation", self.orientation)
        f.addRow("Vf check", self.vf_source)
        f.addRow("Diameter d [px]", drow)
        f.addRow("Control points", self.n_control)
        f.addRow(self.enforce)
        f.addRow(self.source_info)

        # --- advanced: every value 0 = derived from the diameter
        def auto(spin, text):
            spin.setSpecialValueText(f"auto ({text})")
            spin.valueChanged.connect(self._settings_changed)
            return spin

        self.max_shift = auto(_dspin(0.0, 100.0, 0.0, 1, "Tracking: largest distance from "
                                     "a fibre's predicted centre [px]"), "0.3 d")  # fmt: skip
        self.max_gap = self._spin(0, 100, 3, "Tracking: slices a fibre may miss")
        self.max_gap.valueChanged.connect(self._settings_changed)
        self.min_area = self._spin(0, 100000, 0, "Tracking: smaller cross-sections are ignored")
        self.min_area.valueChanged.connect(self._settings_changed)
        self.min_track = auto(self._spin(0, 100000, 0, "Tracking pieces spanning fewer "
                                         "slices are dropped before mending"), "5 d")  # fmt: skip
        self.bridge_gap = self._spin(1, 1000, 20, "Bridging: most slices between two pieces")
        self.bridge_gap.valueChanged.connect(self._settings_changed)
        self.bridge_distance = auto(_dspin(0.0, 100.0, 0.0, 1, "Bridging: largest distance "
                                           "between two pieces [px]"), "0.5 d")  # fmt: skip
        self.max_overlap = self._spin(
            0, 1000, 15, "Bridging: most slices two pieces of one fibre may run side by side"
        )
        self.max_overlap.valueChanged.connect(self._settings_changed)
        self.seed_every = self._spin(1, 10000, 20, "Filling: seed new fibres every this many "
                                     "slices")  # fmt: skip
        self.seed_every.valueChanged.connect(self._settings_changed)
        self.mismatch = _dspin(0.5, 90.0, 10.0, 1, "Realigning and the check: angle to the "
                               "orientation above which a run mismatches [deg]")  # fmt: skip
        self.mismatch.valueChanged.connect(self._settings_changed)
        self.min_length = self._spin(
            2, 100000, 20, "Removing: shortest line kept [slices], unless at the boundary"
        )
        self.min_length.valueChanged.connect(self._settings_changed)
        self.advanced = QGroupBox("Advanced")
        self.advanced.setCheckable(True)
        self.advanced.setChecked(False)
        inner = QWidget()
        af = QFormLayout(inner)
        af.setContentsMargins(0, 0, 0, 0)
        af.addRow("Max shift [px]", self.max_shift)
        af.addRow("Max gap [slices]", self.max_gap)
        af.addRow("Min cross-section [px]", self.min_area)
        af.addRow("Min piece [slices]", self.min_track)
        af.addRow("Bridge gap [slices]", self.bridge_gap)
        af.addRow("Bridge distance [px]", self.bridge_distance)
        af.addRow("Max overlap [slices]", self.max_overlap)
        af.addRow("Seed every [slices]", self.seed_every)
        af.addRow("Mismatch above [°]", self.mismatch)
        af.addRow("Min length [slices]", self.min_length)
        al = QVBoxLayout(self.advanced)
        al.addWidget(inner)
        inner.setVisible(False)
        self.advanced.toggled.connect(inner.setVisible)

        self.run_button = QPushButton("Run")
        self.run_button.setToolTip(
            "Track, bridge, extend to the ends, fill in, realign, fit Bézier curves and remove "
            "short lines"
        )
        self.run_button.clicked.connect(self.apply)
        self.save_button = QPushButton("Save as result")
        self.save_button.clicked.connect(self.save)
        buttons = QHBoxLayout()
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.save_button)
        self.log_info = QLabel()
        self.log_info.setWordWrap(True)
        self.log_info.setStyleSheet("color: gray")

        # --- display
        self.show_sections = QCheckBox("Cross-sections (red: no line)")
        self.show_sections.setChecked(True)
        self.show_sections.toggled.connect(self._draw)
        self.show_lines = QCheckBox("Centres (green; magenta: mismatch, orange: inferred)")
        self.show_lines.setChecked(True)
        self.show_lines.toggled.connect(self._draw)
        self.show_vf = QCheckBox("Vf difference")
        self.show_vf.setChecked(True)
        self.show_vf.toggled.connect(self._draw)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(40)
        self.opacity.valueChanged.connect(self._draw)
        display = QGroupBox("Display")
        dv = QFormLayout(display)
        dv.addRow(self.show_sections)
        dv.addRow(self.show_lines)
        dv.addRow(self.show_vf)
        dv.addRow("Opacity", self.opacity)
        hint = QLabel(
            "Click the cross-section for the longitudinal section · wheel: zoom · double click: fit"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray")
        dv.addRow(hint)

        left = QVBoxLayout(self.controls)
        left.addWidget(inputs)
        left.addWidget(self.advanced)
        left.addLayout(buttons)
        left.addWidget(self.log_info)
        left.addWidget(display)
        left.addStretch(1)

        # --- views, under a banner with the check
        self.check_info = QLabel()
        self.check_info.setWordWrap(True)
        self.check_info.setStyleSheet(  # the theme's colours: readable in light and dark
            "font-size: 11pt; padding: 6px; background: palette(alternate-base);"
            " border: 1px solid palette(mid)"
        )
        self.cross = ClickCanvas()
        self.overlay = self.cross.add_layer()
        self.vf_item = self.cross.add_layer()
        self.cross_line = section_line(self.cross)
        self.ok_marks = _marks(self.cross, "#30e030")
        self.bad_marks = _marks(self.cross, "#ff30ff")
        self.inferred_marks = _marks(self.cross, "#ff9900")
        self.cross.clicked.connect(self._clicked)
        self.cross.setMouseTracking(True)
        self.cross.hovered.connect(self._hovered)
        self.readout = QLabel(" ")
        self.legend = _legend()
        self.long = SliceCanvas()
        self.long_line = section_line(self.long)
        self.long_ok = _marks(self.long, "#ffe000", fill=False, width=2)
        self.long_bad = _marks(self.long, "#ff30ff", fill=False, width=3)
        self.long_inferred = _marks(self.long, "#ff9900", fill=False, width=3)
        views = QSplitter()
        for title, canvas in (("Cross-section", self.cross), ("Longitudinal", self.long)):
            box = QWidget()
            v = QVBoxLayout(box)
            v.setContentsMargins(0, 0, 0, 0)
            v.addWidget(QLabel(title))
            v.addWidget(canvas, 1)
            if canvas is self.cross:
                v.addWidget(self.legend)
                v.addWidget(self.readout)
            views.addWidget(box)
        views.setSizes([560, 440])
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(self.check_info)
        rv.addWidget(views, 1)
        self._assemble(right)
        self.refresh()

    # --- inputs -------------------------------------------------------------------------

    def refresh(self) -> None:
        """Refill the input lists; keep what is chosen if it is still there."""
        results = self.state.results

        def fill_combo(combo, items, none=None) -> bool:
            current = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            if none:
                combo.addItem(none, None)
            for r in items:
                combo.addItem(swatch(r.color), r.name, r)
            i = next((j for j in range(combo.count()) if same_run(combo.itemData(j), current)), 0)
            combo.setCurrentIndex(i if combo.count() else -1)
            combo.blockSignals(False)
            return current is not combo.currentData()

        sources = [r for r in results if usable(r)]
        orient = [
            r
            for r in results
            if isinstance(r, ResultLayer) and {"theta", "phi"} <= set(r.maps.maps)
        ]
        source_changed = fill_combo(self.source, sources)
        orient_changed = fill_combo(self.orientation, orient, "(none)")
        vf_changed = fill_combo(self.vf_source, sources, "(none)")
        if source_changed or (self.layer is None and self.source.count()):
            self._source_changed()
        else:
            if vf_changed:
                self._vf_changed()
            if orient_changed:
                self._settings_changed()

    def reset(self) -> None:
        """The volume changed: forget the input."""
        self.layer = None
        self.refresh()

    def _source_changed(self) -> None:
        layer = self.source.currentData()
        self.layer = layer
        is_classes = isinstance(layer, LabelLayer)
        self.fibre_class.setEnabled(is_classes)
        self.fibre_class.blockSignals(True)
        self.fibre_class.clear()
        if is_classes:
            self.fibre_class.addItems(layer.classes)
            fib = next((i for i, c in enumerate(layer.classes) if "fib" in c.lower()), 0)
            self.fibre_class.setCurrentIndex(fib)
        self.fibre_class.blockSignals(False)
        s = self.state
        if layer is None or s.volume is None:
            self.stack = self.mask = None
            self.source_info.setText(
                "Segment a region along z first (Analysis → Segmentation → Otsu or InSegt)."
            )
        else:
            self.first = layer.bounds[0].start
            self.stack = s.volume[layer.bounds]
            self.mask = np.ones(self.stack.shape[1:], bool)
            h, w = self.stack.shape[1:]
            self.point = (h / 2.0, w / 2.0)
            self.source_info.setText(
                f"{layer.region}: {self.stack.shape[0]} slices along z. Only fibres running "
                "along z through the region are tracked."
            )
        self._reset_slider()
        self._objects_changed()
        self._vf_changed()
        self._show_slice(fit=True)

    def _objects_changed(self) -> None:
        """The cross-sections: the objects, or the fibre class split by watershed."""
        layer = self.layer
        self.objects = None
        self._centroids = {}
        if isinstance(layer, ObjectLayer):
            self.objects = layer.labels
        elif isinstance(layer, LabelLayer):
            binary = layer.labels == self.fibre_class.currentIndex() + 1
            self.objects = split_stack(binary, max(1, round(0.3 * self.diameter.value())))
        self._clear_result()

    def _vf_changed(self) -> None:
        """Fibre pixels of the Vf check, if it covers the same region."""
        r = self.vf_source.currentData()
        self.vf_binary = None
        self._vf_cache = None
        self._vf_error = ""
        if r is not None and self.layer is not None:
            if r.bounds != self.layer.bounds:
                self._vf_error = f"{r.name} must cover the same region as the cross-sections."
            elif isinstance(r, LabelLayer):  # every class but the last (the matrix, say)
                self.vf_binary = (r.labels > 0) & (r.labels < len(r.classes))
            else:
                self.vf_binary = r.labels > 0
        self._check()

    def estimate_diameter(self) -> None:
        """The median nearest-neighbour distance of the centroids in the middle slices."""
        if self.objects is None:
            return
        n = self.objects.shape[0]
        d = []
        for k in np.linspace(0, n - 1, min(n, 5)).astype(int):
            pts = self.centroids(k)
            if len(pts) > 2:
                d.append(cKDTree(pts).query(pts, k=2)[0][:, 1])
        if d:
            self.diameter.setValue(float(np.median(np.concatenate(d))))

    def centroids(self, k: int) -> np.ndarray:
        """Centroids ``(row, col)`` of the cross-sections of slice ``k``."""
        if k not in self._centroids:
            lab = self.objects[k]
            ids = np.unique(lab)
            ids = ids[ids > 0]
            pts = np.array(ndimage.center_of_mass(lab > 0, lab, ids)).reshape(-1, 2) + 0.5
            self._centroids[k] = pts
        return self._centroids[k]

    def settings(self) -> Settings:
        def value(spin):
            return None if spin.value() == spin.minimum() else spin.value()

        min_track = value(self.min_track)
        return Settings(
            diameter=self.diameter.value(),
            n_control=self.n_control.value(),
            max_shift=value(self.max_shift),
            max_gap=self.max_gap.value(),
            min_area=self.min_area.value(),
            min_track=None if min_track is None else int(min_track),
            bridge_gap=self.bridge_gap.value(),
            bridge_distance=value(self.bridge_distance),
            max_overlap=self.max_overlap.value(),
            seed_every=self.seed_every.value(),
            mismatch=self.mismatch.value(),
            min_length=self.min_length.value(),
            enforce=self.enforce.isChecked(),
        )

    def _drift(self):
        r = self.orientation.currentData()
        if r is None or self.layer is None:
            return None
        offset = tuple(
            b.start - m.start for b, m in zip(self.layer.bounds, r.maps.bounds, strict=True)
        )
        return drift_from_angles(r.maps.maps["theta"], r.maps.maps["phi"], 0, offset)

    # --- run ----------------------------------------------------------------------------

    def _clear_result(self) -> None:
        self.result = None
        self.angles = None
        self.stale = False
        self.log_info.setText("")
        self._check()

    @staticmethod
    def _find(combo: QComboBox, run, part, name) -> int:
        """The item of a result: of its run (and part) if known, else of its name; -1."""
        for j in range(combo.count()):
            r = combo.itemData(j)
            if r is not None and run is not None and r.params.get("run") == run:
                if r.params.get("part", 0) == part:
                    return j
        return next((j for j in range(combo.count()) if combo.itemText(j) == name), -1)

    def _restore_run(self, layer) -> str:
        p = layer.params
        self.refresh()
        notes = []

        def put(spin, value):  # None: the spin's "auto"
            spin.setValue(spin.minimum() if value is None else value)

        for name in ("diameter", "max_shift", "bridge_distance", "mismatch"):
            if name in p:
                put(getattr(self, name), None if p[name] is None else float(p[name]))
        for name in (
            "n_control",
            "max_gap",
            "min_area",
            "min_track",
            "bridge_gap",
            "max_overlap",
            "seed_every",
            "min_length",
        ):
            if name in p:
                put(getattr(self, name), None if p[name] is None else int(p[name]))
        self.enforce.setChecked(bool(p.get("enforce", False)))
        i = self._find(self.source, p.get("source_run"), p.get("source_part", 0), p["source"])
        if i < 0:
            notes.append(f"Its cross-sections, {p['source']}, are gone.")
        else:
            self.source.blockSignals(True)
            self.source.setCurrentIndex(i)
            self.source.blockSignals(False)
            self._source_changed()
        if p.get("fibre_class") and self.fibre_class.findText(p["fibre_class"]) >= 0:
            self.fibre_class.setCurrentIndex(self.fibre_class.findText(p["fibre_class"]))
        if p.get("orientation"):
            j = self._find(self.orientation, p.get("orientation_run"), 0, p["orientation"])
            if j < 0:
                notes.append(f"Its orientation, {p['orientation']}, is gone.")
            self.orientation.setCurrentIndex(max(j, 0))
        else:
            self.orientation.setCurrentIndex(0)
        if p.get("vf_check"):
            j = self._find(
                self.vf_source, p.get("vf_check_run"), p.get("vf_check_part", 0), p["vf_check"]
            )
            if j < 0:
                notes.append(f"Its Vf check, {p['vf_check']}, is gone.")
            self.vf_source.setCurrentIndex(max(j, 0))
        else:
            self.vf_source.setCurrentIndex(0)
        self._clear_result()
        self._enable()
        return " ".join(notes)

    def _settings_changed(self) -> None:
        if self.result is not None:
            self.stale = True
        self._check()

    def apply(self) -> None:
        """Track and mend every slice (in a thread); the result is shown, not yet saved."""
        if self.objects is None:
            return
        objects, settings, drift = self.objects, self.settings(), self._drift()

        def compute(progress):
            return run(objects, settings, drift, progress)

        def done(result: Result) -> None:
            self.result = result
            self.stale = False
            self.angles = (
                mismatch_angles(result.centres, result.offsets, drift, result.settings.sigma)
                if drift is not None
                else None
            )
            self._vf_cache = None
            self.log_info.setText("<br>".join(result.log))
            self._check()

        self._run(compute, done, "Tracking the fibres", stoppable=True)

    # --- check --------------------------------------------------------------------------

    def _check(self) -> None:
        """The banner: what the run gave, and how it compares with the inputs."""
        r = self.result
        text = []
        if self.layer is None:
            pass
        elif r is None:
            text.append("Set the diameter and press Run.")
        else:
            text.append(
                f"<b>{r.count:,} fibres</b>: {r.through:,} through all {r.shape[0]} slices, "
                f"{r.broken:,} broken fibres (an end inside the region) and "
                f"{r.side_pieces:,} pieces stuck to a side deleted."
            )
            text.append(self._coverage_text())
            m = int(r.inferred.sum())
            if m:
                text.append(f"{m:,} points inferred to connect fibres (orange).")
            if self.angles is not None and self.angles.size:
                bad = np.nanmean(self.angles > self.mismatch.value())
                text.append(f"{100 * bad:.1f} % of the centres mismatch the orientation.")
            if self.vf_binary is not None:
                text.append(self._vf_text())
            if self.stale:
                text.append("<span style='color:#c05000'>Settings changed: Run again.</span>")
        if getattr(self, "_vf_error", ""):
            text.append(self._vf_error)
        self.check_info.setText(" ".join(text))
        self._enable()
        self._draw()

    def _points(self, k: int) -> np.ndarray:
        c = self.result.centres
        return c[np.floor(c[:, 0]).astype(int) == k]

    def _uncovered(self, k: int) -> np.ndarray:
        """Per cross-section of slice ``k``: no line passes within a third of a diameter."""
        pc = self.centroids(k)
        lp = self._points(k)[:, 1:]
        if not len(pc):
            return np.zeros(0, bool)
        if not len(lp):
            return np.ones(len(pc), bool)
        return cKDTree(lp).query(pc)[0] > self.result.settings.diameter / 3.0

    def _coverage_text(self) -> str:
        n = self.objects.shape[0]
        missed = total = 0
        for k in np.linspace(0, n - 1, min(n, 12)).astype(int):
            u = self._uncovered(k)
            missed += int(u.sum())
            total += len(u)
        share = missed / total if total else 0.0
        return f"{100 * share:.1f} % of the cross-sections have no line."

    def _vf_maps(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The volume fractions of slice ``k``: from the Vf check, from the lines."""
        d = self.result.settings.diameter
        key = (k, d, id(self.result), id(self.vf_binary))
        if self._vf_cache is None or self._vf_cache[0] != key:
            pts = self._points(k)[:, 1:]
            seg = local_vf(self.vf_binary[k], 3.0 * d)
            lines = tracks_vf(pts, self.vf_binary.shape[1:], d, 3.0 * d)
            self._vf_cache = (key, seg, lines)
        return self._vf_cache[1], self._vf_cache[2]

    def _vf_text(self) -> str:
        n = self.objects.shape[0]
        diffs = []
        for k in np.linspace(0, n - 1, min(n, 9)).astype(int):
            seg, lines = self._vf_maps(k)
            diffs.append(np.mean(seg - lines))
        return f"Mean Vf difference {np.mean(diffs):+.3f} (fibre pixels minus lines)."

    def _hovered(self, row: float, column: float) -> None:
        """Read the volume fractions under the pointer."""
        if self.stack is None or self.vf_binary is None or self.result is None:
            self.readout.setText(" ")
            return
        h, w = self.stack.shape[1:]
        r, c = int(row), int(column)
        if not (0 <= r < h and 0 <= c < w):
            self.readout.setText(" ")
            return
        seg, lines = self._vf_maps(self.slider.value())
        d = seg[r, c] - lines[r, c]
        what = (
            "fibre without lines"
            if d > 0.05
            else "more lines than fibre" if d < -0.05 else "balanced"
        )
        self.readout.setText(
            f"At ({r}, {c}): Vf segmentation {seg[r, c]:.2f} − Vf lines {lines[r, c]:.2f} "
            f"= <b>{d:+.2f}</b> ({what})"
        )

    # --- views --------------------------------------------------------------------------

    def _show_slice(self, fit: bool = False) -> None:
        if self.stack is None:
            for canvas in (self.cross, self.long):
                canvas.clear()
            self._slice_text()
            return
        self.cross.show_grey(self._grey(self.slider.value()), self.mask, fit=fit)
        self._slice_text()
        self._draw()

    def _clicked(self, row: float, column: float) -> None:
        h, w = self.stack.shape[1:]
        self.point = (min(max(row, 0.0), h - 1.0), min(max(column, 0.0), w - 1.0))
        self._draw()

    def _draw(self) -> None:
        if self.stack is None or not hasattr(self, "long_bad"):
            return
        k = self.slider.value()
        n, h, w = self.stack.shape
        alpha = self.opacity.value() / 100.0
        r = self.result
        # cross-sections: in their colours before a run, after it red where no line passes
        overlay = QPixmap()
        if self.objects is not None and self.show_sections.isChecked():
            lab = self.objects[k]
            if r is None:
                overlay = rgba_pixmap(objects_overlay(lab, round(255 * alpha)))
            else:
                ids = np.unique(lab)
                ids = ids[ids > 0]
                missing = np.zeros(int(lab.max()) + 1, bool)
                missing[ids[self._uncovered(k)]] = True
                rgba = np.zeros(lab.shape + (4,), np.uint8)
                red = missing[lab]
                rgba[red] = (255, 40, 40, round(255 * max(alpha, 0.5)))
                overlay = rgba_pixmap(rgba)
        self.overlay.setPixmap(overlay)
        if r is not None and self.vf_binary is not None and self.show_vf.isChecked():
            seg, lines = self._vf_maps(k)
            self.vf_item.setPixmap(rgba_pixmap(_vf_overlay(seg - lines, alpha)))
        else:
            self.vf_item.setPixmap(QPixmap())
        self.legend.setVisible(self.vf_binary is not None)
        # longitudinal section along the row clicked
        row = int(self.point[0])
        c0 = max(0, int(self.point[1]) - _LONG_HALF_WIDTH)
        c1 = min(w, int(self.point[1]) + _LONG_HALF_WIDTH + 1)
        lo, hi = self.state.window
        grey = (self.stack[:, row, c0:c1].astype(np.float32) - lo) * (255.0 / (hi - lo))
        self.long.show_grey(
            np.clip(grey, 0, 255).astype(np.uint8), np.ones((n, c1 - c0), bool), fit=True
        )
        self.cross_line.setLine(QLineF(c0, row + 0.5, c1, row + 0.5))
        self.long_line.setLine(QLineF(0, k + 0.5, c1 - c0, k + 0.5))
        paths = [QPainterPath() for _ in range(6)]  # ok, bad; long ok, bad; inferred x2
        if r is not None and self.show_lines.isChecked():
            cen, off = r.centres, r.offsets
            bad = np.zeros(len(cen), bool)
            if self.angles is not None and len(self.angles) == len(cen):
                bad = self.angles > self.mismatch.value()
            d = r.settings.diameter
            dot = max(1.5, d / 5.0)
            inferred = r.inferred
            for i in np.flatnonzero(np.floor(cen[:, 0]).astype(int) == k):
                which = 4 if inferred[i] else int(bad[i])
                paths[which].addEllipse(QPointF(cen[i, 2], cen[i, 1]), dot, dot)
            # centre lines passing within half a diameter of the section row
            for f in range(len(off) - 1):
                p = cen[off[f] : off[f + 1]]
                if not (np.abs(p[:, 1] - (row + 0.5)) <= d / 2.0).any():
                    continue
                xs, ks = p[:, 2] - c0, p[:, 0]
                if (xs < 0).all() or (xs > c1 - c0).all():
                    continue
                paths[2].moveTo(QPointF(xs[0], ks[0]))
                for x, kk in zip(xs[1:], ks[1:], strict=True):
                    paths[2].lineTo(QPointF(x, kk))
                for j in np.flatnonzero(bad[off[f] + 1 : off[f + 1]]) + 1:
                    paths[3].moveTo(QPointF(xs[j - 1], ks[j - 1]))
                    paths[3].lineTo(QPointF(xs[j], ks[j]))
                for j in np.flatnonzero(inferred[off[f] + 1 : off[f + 1]]) + 1:
                    paths[5].moveTo(QPointF(xs[j - 1], ks[j - 1]))
                    paths[5].lineTo(QPointF(xs[j], ks[j]))
        for item, path in zip(
            (
                self.ok_marks,
                self.bad_marks,
                self.long_ok,
                self.long_bad,
                self.inferred_marks,
                self.long_inferred,
            ),
            paths,
            strict=True,
        ):
            item.setPath(path)

    def _enable(self) -> None:
        running = self._thread is not None
        self.controls.setEnabled(not running)
        self.run_button.setEnabled(not running and self.objects is not None)
        self.save_button.setEnabled(not running and self.result is not None)

    # --- save ---------------------------------------------------------------------------

    def save(self) -> None:
        """Add the fibres as a new result: centre lines and voxels of the diameter."""
        r, layer = self.result, self.layer
        if r is None or layer is None:
            return
        d = r.settings.diameter
        start = np.array([b.start for b in layer.bounds], np.float64)
        first = r.centres[r.offsets[:-1], 0]
        last = r.centres[r.offsets[1:] - 1, 0]
        length = last - first + 1
        guide = self.orientation.currentData()
        check = self.vf_source.currentData()
        summary = (
            f"UD fibres along z from {layer.name}"
            + (f", guided by {guide.name}" if guide is not None else "")
            + f"; diameter {d:g} px. {r.count:,} fibres, {r.through:,} through all "
            f"{r.shape[0]} slices, {r.broken:,} broken fibres and {r.side_pieces:,} side "
            "pieces deleted.<br>" + "<br>".join(r.log)
        )
        self.resultReady.emit(
            ObjectLayer(
                name=f"Fibres · {layer.region}",
                region=layer.region,
                params={
                    "axis": "z",
                    "tracked": True,
                    "source": layer.name,
                    "source_run": layer.params.get("run"),
                    "source_part": layer.params.get("part", 0),
                    "source_made": layer.params.get("made"),
                    "fibre_class": (
                        self.fibre_class.currentText() if isinstance(layer, LabelLayer) else None
                    ),
                    "orientation": None if guide is None else guide.name,
                    "orientation_run": None if guide is None else guide.params.get("run"),
                    "orientation_made": None if guide is None else guide.params.get("made"),
                    "vf_check": None if check is None else check.name,
                    "vf_check_run": None if check is None else check.params.get("run"),
                    "vf_check_part": None if check is None else check.params.get("part", 0),
                    **self._tags("ud_fibres"),
                    "part": 0,
                    "parts": 1,
                    **asdict(r.settings),
                    "log": list(r.log),
                },
                bounds=layer.bounds,
                labels=render(r.centres, r.offsets, r.shape, d),
                summary=summary,
                color=layer.color,
                stats={"length (slices)": describe(length)},
                lines=(r.centres + start, r.offsets.copy()),
                draw="lines",
                inferred=r.inferred.copy() if r.inferred.any() else None,
            )
        )
