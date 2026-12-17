"""Analysis → UD fibre tracking → Generate FE mesh: a conforming tetrahedral mesh of the
fibres and the matrix, from tracked fibres, in its own window.

The mesh (:func:`~inspection.plugin.ud_fiber_track.mesh.fibre_mesh`, with gmsh) is built
from the fibres' centre lines and diameter: each fibre a solid lofted through circles along
its centre line, fragmented with the box of the region, so fibres and matrix share their
interface nodes. It is in physical units (the voxel spacing of the volume), linear (TET4)
or quadratic (TET10), and can be saved for FEAX (``.npz``: ``points``, ``cells``,
``ele_type``, and per element ``material``, ``fibre``, ``direction``) or as a VTK
unstructured grid (``.vtu``, e.g. for ParaView). The preview shows the mesh cut by the
slice shown, fibre elements in colour. Needs gmsh (``pip install gmsh``).

Each mesh made joins the Results panel (``resultReady``, a
:class:`~inspection.gui.results.MeshLayer`) and is drawn over the slices; Results → Edit
brings its settings back here, and generating again replaces it.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsPathItem,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from inspection.gui.region_window import SliceCanvas, SliceWindow, swatch
from inspection.gui.results import MeshLayer
from inspection.gui.runs import same_run
from inspection.gui.state import ViewerState
from inspection.plugin.ud_fiber_track.mesh import FeMesh, fibre_mesh

__all__ = ["MeshWindow", "describe_mesh"]


def describe_mesh(i: dict) -> str:
    """What a mesh's ``info`` says, as HTML."""
    dropped = ""
    if i.get("fibres_dropped"):
        why = (
            "still too close after shifting"
            if i.get("resolve") == "shift"
            else f"they would have to shrink below "
            f"{100 * i['min_diameter'] / i['diameter']:.0f} % of the diameter"
        )
        dropped = f"; {i['fibres_dropped']:,} left out ({why})"
    if i.get("fibres_doubled"):
        dropped += (
            f"; {i['fibres_doubled']:,} of them doubled across the sides (a copy within "
            "half a diameter of another fibre, more fibres than the interior's density)"
        )
    if i.get("fibres_thinned"):
        dropped += (
            f"; {i['fibres_thinned']:,} of them thinned out of a jam (packed too "
            "densely to keep the matrix gap between all)"
        )
    if i.get("resolve") == "shift" and "fibres_shifted" in i:
        dropped += (
            f"; {i['fibres_shifted']:,} shifted apart (mean {i['shift_mean']:.2f} px, "
            f"at most {i['shift_max']:.2f} px)"
        )
    seconds = sum(i.get("seconds", {}).values())
    sizes = ""
    if "fibre_size" in i:
        sizes = (
            f" Elements {i.get('surface_size', i['size']):.2f} px at the fibres' surfaces "
            f"({i['curvature']} around), growing to {i['size']:.2f} px in the matrix and "
            f"{i['fibre_size']:.2f} px in the fibres' cores"
            + (
                f" (scaled to aim at {i['target_elements']:,}: {i['mesh_passes']} "
                f"meshing{'s' if i['mesh_passes'] > 1 else ''})"
                if i.get("target_elements")
                else ""
            )
            + (
                f"; {i['aspect']:g} times longer along the fibres"
                if i.get("aspect", 1.0) != 1.0
                else ""
            )
            + "."
        )
    return (
        f"<b>{i['nodes']:,} nodes, {i['elements']:,} tetrahedra</b> "
        f"({i['ele_type']}) in {seconds:.0f} s. {i['fibres']:,} fibres{dropped}. "
        f"Fibre volume fraction {i['volume_fraction']:.3f}"
        + (
            f"; {i['fibres_shrunk']:,} fibres shrunk to keep the gap (smallest "
            f"diameter {i['smallest_diameter']:.2f} px)"
            if i.get("fibres_shrunk")
            else ""
        )
        + f". Element quality (gamma, 1: regular): "
        f"worst {i['quality_min']:.3f}, 1 % below {i['quality_p1']:.3f}; "
        f"{i['quality_below_0.1']:,} below 0.1." + sizes
        + (
            f" Periodic: {i['periodic_fibres_blended']:,} fibres near the sides "
            f"blended, {i['periodic_pairs']:,} node pairs on opposite sides."
            if i.get("periodic")
            else ""
        )
    )


def usable(r) -> bool:
    """Tracked fibres along z with centre lines."""
    from inspection.gui.results import ObjectLayer

    return (
        isinstance(r, ObjectLayer)
        and r.lines is not None
        and r.params.get("axis", "z") == "z"
        and not r.params.get("reconstructed", False)
    )


def _auto(lo: float, hi: float, text: str, tip: str) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(2)
    s.setSingleStep(0.25)
    s.setValue(lo)
    s.setSpecialValueText(f"auto ({text})")
    s.setKeyboardTracking(False)
    s.setToolTip(tip)
    return s


def _path_item(canvas: SliceCanvas, pen: str, brush: str | None) -> QGraphicsPathItem:
    item = QGraphicsPathItem()
    p = QPen(QColor(pen))
    p.setCosmetic(True)
    p.setWidth(1)
    item.setPen(p)
    if brush is not None:
        item.setBrush(QBrush(QColor(brush)))
    item.setZValue(100)
    canvas.scene().addItem(item)
    return item


class MeshWindow(SliceWindow):
    """Generate a finite-element mesh from tracked fibres; call :meth:`refresh` when the
    results change."""

    def __init__(self, state: ViewerState, parent: QWidget | None = None):
        super().__init__(state, "Generate FE mesh", parent)
        self.axis = 0
        self.layer = None
        self.lines: tuple[np.ndarray, np.ndarray] | None = None  # stack coordinates
        self.mesh: FeMesh | None = None

        self.source = QComboBox()
        self.source.setToolTip("Tracked fibres (Analysis → UD fibre tracking → Track)")
        self.source.currentIndexChanged.connect(self._source_changed)
        self.diameter = QDoubleSpinBox()
        self.diameter.setRange(0.5, 1000.0)
        self.diameter.setDecimals(1)
        self.diameter.setValue(10.0)
        self.diameter.setKeyboardTracking(False)
        self.diameter.setToolTip("Fibre diameter [pixels]")
        self.size = _auto(0.0, 100.0, "d / 4", "Element size in the matrix away from "
                          "the fibres [pixels]")  # fmt: skip
        self.fibre_size = _auto(0.0, 100.0, "2 × matrix", "Element size in the fibres' "
                                "cores [pixels]")  # fmt: skip
        self.curvature = QSpinBox()
        self.curvature.setRange(6, 64)
        self.curvature.setValue(16)
        self.curvature.setKeyboardTracking(False)
        self.curvature.setToolTip(
            "Elements around a fibre's circumference: the size at the fibres' surfaces. "
            "The sizes grow from there with the distance from the nearest surface, up to "
            "the matrix and fibre sizes; a thin gap of matrix keeps two elements across"
        )
        self.target = QSpinBox()
        self.target.setRange(0, 50_000_000)
        self.target.setSingleStep(100_000)
        self.target.setValue(0)  # off: the sizes as given
        self.target.setGroupSeparatorShown(True)
        self.target.setSpecialValueText("off (the sizes as given)")
        self.target.setKeyboardTracking(False)
        self.target.setToolTip(
            "Aim at about this many elements: the sizes above are scaled together (their "
            "ratios kept) and the mesh made again, up to four times, until within 10 %"
        )
        self.aspect = QDoubleSpinBox()
        self.aspect.setRange(1.0, 20.0)
        self.aspect.setDecimals(1)
        self.aspect.setSingleStep(0.5)
        self.aspect.setValue(4.0)
        self.aspect.setKeyboardTracking(False)
        self.aspect.setToolTip(
            "Elements this many times longer along the fibres (z) than across, so about as "
            "many times fewer; 1: equal in all directions"
        )
        self.sections = _auto(0.0, 1000.0, "d", "Distance between the circles each fibre is "
                              "lofted through [slices]")  # fmt: skip
        self.gap = _auto(0.0, 100.0, "0.05 d", "Least matrix width kept between fibres "
                         "[pixels]; closer fibres are shrunk there")  # fmt: skip
        self.side_margin = _auto(0.0, 100.0, "0.1 d", "How far from grazing a side the "
                                 "fibres are kept [pixels]: a fibre crossing a side crosses "
                                 "it by this at every section, so it tilts by about twice "
                                 "this over the section spacing there; smaller tilts less "
                                 "but meshing may fail")  # fmt: skip
        self.resolve = QComboBox()
        self.resolve.addItem("Shift apart (keep the diameter)", "shift")
        self.resolve.addItem("Shrink (down to the min diameter)", "shrink")
        self.resolve.setToolTip(
            "Fibres closer than the diameter plus the gap: moved apart pair by pair, "
            "smoothly along z, or shrunk; any that cannot be resolved are left out"
        )
        self.resolve.currentIndexChanged.connect(self._settings_changed)
        self.resolve.currentIndexChanged.connect(
            lambda _: self.min_diameter.setEnabled(self.resolve.currentData() == "shrink")
        )
        self.min_diameter = QSpinBox()
        self.min_diameter.setRange(10, 100)
        self.min_diameter.setValue(80)
        self.min_diameter.setSuffix(" %")
        self.min_diameter.setKeyboardTracking(False)
        self.min_diameter.setToolTip(
            "Smallest diameter a fibre may be shrunk to (to keep the gap to its "
            "neighbours), in % of the diameter; a fibre that would have to shrink further "
            "is left out"
        )
        self.min_diameter.valueChanged.connect(self._settings_changed)
        self.min_diameter.setEnabled(False)  # shift apart by default
        self.order = QComboBox()
        self.order.addItem("Linear (TET4)", 1)
        self.order.addItem("Quadratic (TET10)", 2)
        self.optimize = QCheckBox("Optimise the elements (Netgen; slower)")
        self.optimize.setChecked(True)
        self.periodic = QGroupBox("Enforce periodic (sides)")
        self.periodic.setCheckable(True)
        self.periodic.setChecked(False)
        self.periodic.setToolTip(
            "Make the morphology periodic across the sides: the fibres' lateral "
            "displacement field is solved with a Helmholtz equation under periodic boundary "
            "conditions near the sides, fibres crossing a side enter through the opposite "
            "one, and the nodes of opposite sides match"
        )
        self.periodic_length = _auto(0.0, 1000.0, "d", "Helmholtz length r [pixels]: the "
                                     "smoothing of the displacement field")  # fmt: skip
        self.periodic_band = _auto(0.0, 1000.0, "2 d", "Fibres within this of a side follow "
                                   "the periodic field, beyond twice it their own "
                                   "trajectory [pixels]")  # fmt: skip
        pf = QFormLayout(self.periodic)
        pf.addRow("Helmholtz r [px]", self.periodic_length)
        pf.addRow("Band [px]", self.periodic_band)
        for w in (self.diameter, self.size, self.fibre_size, self.curvature, self.target,
                  self.aspect, self.sections, self.gap, self.side_margin):
            w.valueChanged.connect(self._settings_changed)
        self.order.currentIndexChanged.connect(self._settings_changed)
        self.optimize.toggled.connect(self._settings_changed)
        self.periodic.toggled.connect(self._settings_changed)
        for w in (self.periodic_length, self.periodic_band):
            w.valueChanged.connect(self._settings_changed)
        self.source_info = QLabel()
        self.source_info.setWordWrap(True)
        self.source_info.setStyleSheet("color: gray")
        inputs = QGroupBox("Fibres")
        f = QFormLayout(inputs)
        f.addRow("Result", self.source)
        f.addRow("Diameter [px]", self.diameter)
        f.addRow("Matrix element size [px]", self.size)
        f.addRow("Fibre element size [px]", self.fibre_size)
        f.addRow("Around a fibre [elements]", self.curvature)
        f.addRow("Aim at [elements]", self.target)
        f.addRow("Aspect along fibres", self.aspect)
        f.addRow("Sections every [slices]", self.sections)
        f.addRow("Least gap [px]", self.gap)
        f.addRow("Side margin [px]", self.side_margin)
        f.addRow("Too close", self.resolve)
        f.addRow("Min diameter", self.min_diameter)
        f.addRow("Elements", self.order)
        f.addRow(self.optimize)
        f.addRow(self.periodic)
        f.addRow(self.source_info)
        note = QLabel(
            "Tetrahedra by gmsh, fibres and matrix sharing their interface nodes, in the "
            "units of the voxel spacing. Fibres closer than the diameter plus the gap are "
            "shifted apart or shrunk. It may take a few minutes."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: gray")
        f.addRow(note)

        self.generate_button = QPushButton("Generate")
        self.generate_button.clicked.connect(self.generate)
        self.save_button = QPushButton("Save mesh...")
        self.save_button.setToolTip("FEAX (.npz) or VTK unstructured grid (.vtu)")
        self.save_button.clicked.connect(self._save_dialog)
        buttons = QHBoxLayout()
        buttons.addWidget(self.generate_button)
        buttons.addWidget(self.save_button)
        self.mesh_info = QLabel()
        self.mesh_info.setWordWrap(True)
        self.show_mesh = QCheckBox("Mesh cut by the slice")
        self.show_mesh.setChecked(True)
        self.show_mesh.toggled.connect(self._draw)

        left = QVBoxLayout(self.controls)
        left.addWidget(inputs)
        left.addLayout(buttons)
        left.addWidget(self.mesh_info)
        left.addWidget(self.show_mesh)
        left.addStretch(1)

        self.canvas = SliceCanvas()
        self.fibre_item = _path_item(self.canvas, "#7a4a00", "#80E69F00")  # #AARRGGBB
        self.matrix_item = _path_item(self.canvas, "#56B4E9", None)
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(QLabel("Cross-section (fibre elements orange, matrix edges blue)"))
        v.addWidget(self.canvas, 1)
        self._assemble(box)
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

    def reset(self) -> None:
        """The volume changed: forget the fibres."""
        self.layer = None
        self.refresh()

    def _source_changed(self) -> None:
        layer = self.source.currentData()
        self.layer = layer
        self.mesh = None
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
            sz, sy, sx = s.spacing
            self.source_info.setText(
                f"{len(offsets) - 1:,} fibres in {layer.region}, {self.stack.shape[0]} slices; "
                f"voxel {sx:g} × {sy:g} × {sz:g} (x × y × z)."
            )
        self.mesh_info.setText("")
        self._reset_slider()
        self._show_slice(fit=True)
        self._enable()

    def _restore_run(self, layer) -> str:
        p = layer.params
        self.refresh()
        notes = []
        j = next(
            (
                k
                for k in range(self.source.count())
                if p.get("source_run") is not None
                and self.source.itemData(k).params.get("run") == p["source_run"]
            ),
            self.source.findText(p.get("source", "")),
        )
        if j < 0:
            notes.append(
                f"Its fibres, {p['source']}, are gone." if p.get("source") else
                "It was read from a file: choose the fibres to mesh."
            )  # fmt: skip
        else:
            self.source.blockSignals(True)
            self.source.setCurrentIndex(j)
            self.source.blockSignals(False)
            self._source_changed()

        def put(spin, value):  # None: the spin's "auto"
            spin.blockSignals(True)
            spin.setValue(spin.minimum() if value is None else float(value))
            spin.blockSignals(False)

        if p.get("diameter") is not None:
            put(self.diameter, p["diameter"])
        for name in ("size", "fibre_size", "sections", "gap", "side_margin",
                     "periodic_length", "periodic_band"):
            if name in p:
                put(getattr(self, name), p[name])
        self.curvature.setValue(int(p.get("curvature", 16)))
        self.target.setValue(int(p.get("target_elements") or 0))  # older meshes: off
        self.aspect.setValue(float(p.get("aspect", 1.0)))  # older meshes: isotropic
        if p.get("resolve") is not None:
            self.resolve.setCurrentIndex(max(0, self.resolve.findData(p["resolve"])))
        if p.get("min_diameter_percent") is not None:
            self.min_diameter.setValue(int(p["min_diameter_percent"]))
        self.order.setCurrentIndex(max(0, self.order.findData(int(p.get("order", 1)))))
        self.optimize.setChecked(bool(p.get("optimize", True)))
        self.periodic.setChecked(bool(p.get("periodic", False)))
        if j >= 0:  # the mesh made, shown until generated again
            self.mesh = layer.mesh
            self.mesh_info.setText(describe_mesh(layer.mesh.info))
            self._draw()
        self._enable()
        return " ".join(notes)

    def _settings_changed(self) -> None:
        if self.mesh is not None:
            self.mesh_info.setText(
                self.mesh_info.text().split("<br><span")[0]
                + "<br><span style='color:#c05000'>Settings changed: Generate again.</span>"
            )

    def _value(self, spin: QDoubleSpinBox):
        return None if spin.value() == spin.minimum() else spin.value()

    # --- generate -----------------------------------------------------------------------

    def generate(self) -> None:
        """Build the mesh (in a thread), then show it."""
        if self.lines is None:
            return
        lines, shape = self.lines, self.stack.shape
        d = self.diameter.value()
        size, fibre_size, sections, gap, side_margin = (
            self._value(w) for w in (self.size, self.fibre_size, self.sections, self.gap,
                                     self.side_margin)
        )
        curvature, target = self.curvature.value(), self.target.value() or None
        aspect = self.aspect.value()
        order, optimize = self.order.currentData(), self.optimize.isChecked()
        periodic = self.periodic.isChecked()
        min_d = d * self.min_diameter.value() / 100.0
        p_length, p_band = self._value(self.periodic_length), self._value(self.periodic_band)
        spacing = tuple(float(v) for v in self.state.spacing)
        origin = tuple(float(b.start) for b in self.layer.bounds)
        try:
            import gmsh  # noqa: F401
        except ImportError:
            QMessageBox.information(
                self, "Generate FE mesh", "The mesh needs gmsh: pip install gmsh"
            )
            return

        def compute(progress):
            return fibre_mesh(
                *lines, shape, d, size, sections, gap, min_d, order=order, optimize=optimize,
                spacing=spacing, origin=origin, progress=progress, periodic=periodic,
                periodic_length=p_length, periodic_band=p_band,
                resolve=self.resolve.currentData(), fibre_size=fibre_size,
                curvature=curvature, target_elements=target, aspect=aspect,
                side_margin=side_margin,
            )  # fmt: skip

        source = self.layer
        settings = {
            "diameter": d,
            "size": size,
            "fibre_size": fibre_size,
            "curvature": curvature,
            "target_elements": target,
            "aspect": aspect,
            "sections": sections,
            "gap": gap,
            "side_margin": side_margin,
            "resolve": self.resolve.currentData(),
            "min_diameter_percent": self.min_diameter.value(),
            "order": order,
            "optimize": optimize,
            "periodic": periodic,
            "periodic_length": p_length,
            "periodic_band": p_band,
        }

        def done(mesh: FeMesh) -> None:
            self.mesh = mesh
            self.mesh_info.setText(describe_mesh(mesh.info))
            self._enable()
            self._draw()
            self.resultReady.emit(
                MeshLayer(
                    name=f"FE mesh · {source.region}",
                    region=source.region,
                    params={
                        "source": source.name,
                        "source_run": source.params.get("run"),
                        "source_part": source.params.get("part", 0),
                        "source_made": source.params.get("made"),
                        **self._tags("mesh"),
                        "part": 0,
                        "parts": 1,
                        **settings,
                    },
                    bounds=source.bounds,
                    mesh=mesh,
                    summary=f"From {source.name}.<br>" + describe_mesh(mesh.info),
                    color=source.color,
                )
            )

        self._run(compute, done, "Meshing", stoppable=True)  # between steps, not in gmsh's

    # --- save ---------------------------------------------------------------------------

    def save_mesh(self, path: str) -> str:
        """Write the mesh: ``.vtu`` as a VTK grid, anything else as FEAX ``.npz``."""
        if self.mesh is None:
            raise ValueError("Generate a mesh first.")
        if path.lower().endswith(".vtu"):
            return str(self.mesh.save_vtu(path))
        return str(self.mesh.save(path))

    def _save_dialog(self) -> None:
        name = "mesh" if self.layer is None else f"mesh_{self.layer.region}".replace(" ", "_")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save mesh", f"{name}.npz", "FEAX mesh (*.npz);;VTK unstructured grid (*.vtu)"
        )
        if path:
            self.busy.setText(f"Saved {self.save_mesh(path)}")

    # --- views --------------------------------------------------------------------------

    def _show_slice(self, fit: bool = False) -> None:
        if self.stack is None:
            self.canvas.clear()
            self._slice_text()
            return
        self.canvas.show_grey(self._grey(self.slider.value()), self.mask, fit=fit)
        self._slice_text()
        self._draw()

    def _draw(self) -> None:
        fibre, matrix = QPainterPath(), QPainterPath()
        if self.mesh is not None and self.show_mesh.isChecked() and self.stack is not None:
            sz, sy, sx = self.state.spacing
            oz, oy, ox = (float(b.start) for b in self.layer.bounds)
            k = self.slider.value()
            polys, mat = self.mesh.section((oz + k + 0.5) * sz)
            px = np.stack([polys[..., 0] / sx - ox, polys[..., 1] / sy - oy], axis=-1)
            for poly, m in zip(px, mat, strict=True):
                corners = poly[~np.isnan(poly[:, 0])]
                path = fibre if m else matrix
                path.addPolygon(QPolygonF([QPointF(x, y) for x, y in corners]))
                path.closeSubpath()
        self.fibre_item.setPath(fibre)
        self.matrix_item.setPath(matrix)

    def _enable(self) -> None:
        running = self._thread is not None
        self.controls.setEnabled(not running)
        self.generate_button.setEnabled(not running and self.lines is not None)
        self.save_button.setEnabled(not running and self.mesh is not None)
