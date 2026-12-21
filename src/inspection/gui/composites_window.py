"""Analysis → Composites: the composites plugin in its own window.

Three tabs share the material chosen at the top:

* **Material**: every property with its unit, provenance and source, and the shear law
  τ–γ. Bundled materials are read-only; "New from this..." copies one into an editable
  user material, saved as YAML in the user's folder (every value required).
* **Elastic**: Voigt and Reuss bounds of the effective elastic constants
  (:func:`~inspection.plugin.composites.elastic.from_directions`).
* **Bending strength**: kink initiation in bending at a beam thickness (GKM, UD or a
  layup) or a strain gradient (NSM, UD), and its increase over the uniform-compression
  kink (Budiansky–Fleck, BF) at the same misalignment.
* **Compressive strength**: compressive strength and stress–strain curve
  (:mod:`~inspection.plugin.composites.compressive_strength`); runs are kept and drawn together.

Both analyses take a misalignment the user specifies (a Gaussian); using an orientation
result instead is opt-in. Plots follow the papers' style; a curve's maximum is marked with
a white-filled marker, as in the papers.
"""

from __future__ import annotations

import copy
import csv
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from inspection.gui import figstyle as fs
from inspection.gui.plotpanel import PlotPanel
from inspection.gui.results import ResultLayer
from inspection.gui.state import ViewerState
from inspection.gui.worker import start_read
from inspection.plugin.composites import (
    compressive_strength,
    elastic,
    gkm,
    nsm,
    shear,
)
from inspection.plugin.composites import material as M

__all__ = ["CompositesWindow"]

_SAMPLES = 200_000  # directions drawn for a specified (Gaussian) misalignment
_CYCLE = [fs.PALETTE[k] for k in ("blue", "vermillion", "green", "purple", "sky", "orange")]
_MAP_LABELS = {
    "angle": "Angle to reference",
    "tilt_x": "Tilt in x",
    "tilt_y": "Tilt in y",
    "theta": "Polar angle θ",
}


def _swatch(color: str) -> QIcon:
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor(color))
    return QIcon(pixmap)


def _spin(lo, hi, value, decimals=3, suffix="") -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setValue(value)
    s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    return s


def _ispin(lo: int, hi: int, value: int) -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(value)
    s.setKeyboardTracking(False)
    return s


def directions_from_angles(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Unit vectors ``(3, n)`` ``[z, y, x]`` from polar and azimuthal angles (deg)."""
    t, p = np.radians(theta), np.radians(phi)
    s = np.sin(t)
    return np.stack([np.cos(t), s * np.sin(p), s * np.cos(p)]).astype(np.float32)


def gaussian_directions(std_x: float, std_y: float, n: int = _SAMPLES, seed: int = 0):
    """Directions whose tilts in x and y are independent Gaussians (deg), about ``z``."""
    rng = np.random.default_rng(seed)
    tx = np.radians(rng.normal(0.0, std_x, n))
    ty = np.radians(rng.normal(0.0, std_y, n))
    v = np.stack([np.ones(n), np.tan(ty), np.tan(tx)])
    return (v / np.linalg.norm(v, axis=0)).astype(np.float32)


class _Source(QGroupBox):
    """Specified misalignment (default) or, opt-in, an orientation result."""

    def __init__(self, state: ViewerState, needs, title="Misalignment", parent=None):
        super().__init__(title, parent)
        self.state = state
        self.needs = needs  # callable(result) -> bool
        self.specified = QRadioButton("Specified")
        self.from_result = QRadioButton("From an orientation result")
        group = QButtonGroup(self)
        group.addButton(self.specified)
        group.addButton(self.from_result)
        self.specified.setChecked(True)
        self.result = QComboBox()
        self.specified_box = QWidget()
        self.result_box = QWidget()
        v = QVBoxLayout(self)
        v.addWidget(self.specified)
        v.addWidget(self.specified_box)
        v.addWidget(self.from_result)
        v.addWidget(self.result_box)
        rl = QFormLayout(self.result_box)
        rl.setContentsMargins(18, 0, 0, 0)
        rl.addRow("Result", self.result)
        self.result_form = rl
        self.specified.toggled.connect(self._mode)
        self.refresh()

    def _mode(self) -> None:
        self.specified_box.setEnabled(self.specified.isChecked())
        self.result_box.setEnabled(self.from_result.isChecked())

    def refresh(self) -> None:
        current = self.layer()
        self.result.clear()
        for r in self.state.results:
            if isinstance(r, ResultLayer) and self.needs(r):
                self.result.addItem(_swatch(r.color), r.name, r)
        if current is not None:
            i = self.result.findText(current.name)
            if i >= 0:
                self.result.setCurrentIndex(i)
        has = self.result.count() > 0
        self.from_result.setEnabled(has)
        if not has:
            self.specified.setChecked(True)
        self._mode()

    def layer(self):
        return self.result.currentData() if self.result.count() else None

    def use_result(self) -> bool:
        return self.from_result.isChecked() and self.layer() is not None


# --- Material ---------------------------------------------------------------------------------


class MaterialTab(QWidget):
    COLUMNS = ("Group", "Property", "Value", "Unit", "Provenance", "Source")

    def __init__(self, window: CompositesWindow):
        super().__init__()
        self.window = window
        self.data: dict | None = None
        self.editing = False

        self.description = QLineEdit()
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        header = self.table.horizontalHeader()
        for c in range(5):
            header.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.itemChanged.connect(lambda *_: self.plot.redraw())
        self.status = QLabel()
        self.status.setStyleSheet("color: gray")

        self.new_button = QPushButton("New from this...")
        self.new_button.clicked.connect(self.new_from_current)
        self.edit_button = QPushButton("Edit")
        self.edit_button.clicked.connect(self.start_edit)
        self.save_button = QPushButton("Save")
        self.save_button.clicked.connect(self.save)
        self.revert_button = QPushButton("Revert")
        self.revert_button.clicked.connect(lambda: self.show_material(self.window.material_name()))
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self.delete)
        buttons = QHBoxLayout()
        for b in (
            self.new_button,
            self.edit_button,
            self.save_button,
            self.revert_button,
            self.delete_button,
        ):
            buttons.addWidget(b)
        buttons.addStretch(1)

        self.plot = PlotPanel(self._render)
        save_fig = QPushButton("Save figure...")
        save_fig.clicked.connect(lambda: self.plot.save_figure("shear_law"))

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        form.addRow("Description", self.description)
        lv.addLayout(form)
        lv.addWidget(self.table, 1)
        lv.addLayout(buttons)
        lv.addWidget(self.status)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(QLabel("Shear law (Ramberg–Osgood)"))
        rv.addWidget(self.plot, 1)
        rv.addWidget(save_fig, 0, Qt.AlignmentFlag.AlignRight)
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([620, 420])
        layout = QVBoxLayout(self)
        layout.addWidget(split)

    def show_material(self, name: str) -> None:
        self.data = M.entries(name)
        self.editing = False
        self._fill()

    def _fill(self) -> None:
        d = self.data
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for group, props in M.SCHEMA.items():
            for prop in props:
                e = d[group][prop]
                row = self.table.rowCount()
                self.table.insertRow(row)
                cells = (
                    group,
                    prop,
                    f"{float(e['value']):.6g}",
                    e["unit"],
                    str(e.get("provenance", "")),
                    str(e.get("source", "")),
                )
                for c, text in enumerate(cells):
                    item = QTableWidgetItem(text)
                    if not (self.editing and c in (2, 4, 5)):
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    if c == 5:
                        item.setToolTip(text)
                    self.table.setItem(row, c, item)
        self.table.blockSignals(False)
        self.description.setText(str(d.get("description", "")))
        self.description.setReadOnly(not self.editing)
        user = M.is_user(d["name"])
        self.edit_button.setEnabled(user and not self.editing)
        self.save_button.setEnabled(self.editing)
        self.revert_button.setEnabled(self.editing)
        self.delete_button.setEnabled(user and not self.editing)
        self.status.setText(
            "Editing: change values, provenance and source, then Save."
            if self.editing
            else (
                "User material (" + str(M.user_dir()) + ")"
                if user
                else "Bundled material (read-only)"
            )
        )
        self.plot.redraw()

    def _collect(self) -> dict:
        d = copy.deepcopy(self.data)
        d["description"] = self.description.text()
        for row in range(self.table.rowCount()):
            group, prop = self.table.item(row, 0).text(), self.table.item(row, 1).text()
            text = self.table.item(row, 2).text().strip()
            d[group][prop]["value"] = float(text) if text else None
            d[group][prop]["provenance"] = self.table.item(row, 4).text()
            d[group][prop]["source"] = self.table.item(row, 5).text()
        return d

    def new_from_current(self) -> None:
        name, ok = QInputDialog.getText(
            self, "New material", "Name of the new material:", text=f"{self.data['name']} (copy)"
        )
        if not ok or not name.strip():
            return
        self.data = copy.deepcopy(self.data)
        self.data["name"] = name.strip()
        self.editing = True
        self._fill()

    def start_edit(self) -> None:
        self.editing = True
        self._fill()

    def save(self) -> None:
        try:
            d = self._collect()
            M.save_user(d)
        except (ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Save material", f"Not saved: {exc}")
            return
        self.window.reload_materials(select=d["name"])

    def delete(self) -> None:
        name = self.data["name"]
        if (
            QMessageBox.question(self, "Delete material", f"Delete the user material {name!r}?")
            != QMessageBox.StandardButton.Yes
        ):
            return
        M.delete_user(name)
        self.window.reload_materials()

    def shear_law(self):
        """The shear law shown: from the table (so edits show at once)."""
        try:
            d = self._collect()["shear_law"]
            return M.ShearLaw(**{k: float(d[k]["value"]) for k in ("G12", "tau_y", "K", "n")})
        except (TypeError, ValueError, KeyError):
            return None

    def _render(self, fig) -> None:
        ax = fig.add_subplot()
        law = self.shear_law() if self.data is not None else None
        if law is None:
            ax.set_axis_off()
            return
        gamma = np.linspace(0.0, 0.05, 400)
        tau = shear.tau_from_gamma(law, gamma)
        ax.plot(100 * gamma, tau, color=fs.PALETTE["black"], lw=2.2, label=self.data["name"])
        ax.plot(
            100 * gamma,
            law.G12 * gamma,
            color=fs.PALETTE["grey"],
            lw=1.2,
            ls=(0, (5, 3)),
            label=r"$G_{12}\,\gamma$",
        )
        ax.set_xlim(0, 5)
        ax.set_ylim(0, 1.15 * float(np.nanmax(tau)))
        ax.set_xlabel(r"Shear strain  $\gamma$  [%]")
        ax.set_ylabel(r"Shear stress  $\tau$  [MPa]")
        fs.simple_legend(ax, loc="lower right")


# --- Elastic ----------------------------------------------------------------------------------


class ElasticTab(QWidget):
    ROWS = ("E1", "E2", "E3", "G12", "G13", "G23", "nu12", "nu13", "nu23")

    def __init__(self, window: CompositesWindow):
        super().__init__()
        self.window = window
        self.result: elastic.ElasticResult | None = None
        self.source = _Source(
            window.state, lambda r: {"theta", "phi"} <= set(r.maps.maps), "Fibre directions"
        )
        self.std_x = _spin(0.0, 30.0, 1.5, 3, " °")
        self.std_y = _spin(0.0, 30.0, 1.5, 3, " °")
        sf = QFormLayout(self.source.specified_box)
        sf.setContentsMargins(18, 0, 0, 0)
        sf.addRow("Std of tilt in x", self.std_x)
        sf.addRow("Std of tilt in y", self.std_y)
        sf.addRow(
            QLabel(
                f"<span style='color:gray'>Gaussian tilts about z, {_SAMPLES:,} directions</span>"
            )
        )
        self.min_aniso = _spin(0.0, 1.0, 0.0, 2)
        self.min_aniso.setToolTip("Leave out voxels with a lower anisotropy (needs that map)")
        self.source.result_form.addRow("Min. anisotropy", self.min_aniso)
        self.frame = QComboBox()
        self.frame.addItem("Mean fibre direction", "mean")
        self.frame.addItem("Array axes (1 = z, 2 = y, 3 = x)", "array")
        run = QPushButton("Run")
        run.clicked.connect(self.run)
        save = QPushButton("Save CSV...")
        save.clicked.connect(self.save_csv)

        self.table = QTableWidget(len(self.ROWS), 3)
        self.table.setHorizontalHeaderLabels(["UD ply", "Voigt (upper)", "Reuss (lower)"])
        self.table.setVerticalHeaderLabels(
            [
                "E1 [MPa]",
                "E2 [MPa]",
                "E3 [MPa]",
                "G12 [MPa]",
                "G13 [MPa]",
                "G23 [MPa]",
                "ν12",
                "ν13",
                "ν23",
            ]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.info = QLabel()
        self.info.setWordWrap(True)

        left = QVBoxLayout()
        left.addWidget(self.source)
        form = QFormLayout()
        form.addRow("Frame", self.frame)
        left.addLayout(form)
        left.addWidget(run)
        left.addStretch(1)
        right = QVBoxLayout()
        right.addWidget(self.table, 1)
        right.addWidget(self.info)
        right.addWidget(save, 0, Qt.AlignmentFlag.AlignRight)
        layout = QHBoxLayout(self)
        layout.addLayout(left)
        layout.addLayout(right, 1)

    def _ud(self, m) -> list[float]:
        p, g = m.ply, m.shear_law
        return [p.E1, p.E2, p.E2, g.G12, g.G12, p.G23, p.nu12, p.nu12, p.nu23]

    def run(self) -> None:
        m = self.window.material()
        frame = self.frame.currentData()
        if self.source.use_result():
            layer = self.source.layer()
            maps = layer.maps.maps
            threshold = self.min_aniso.value()
            label = layer.name

            def compute(progress=None):
                ok = np.isfinite(maps["theta"]) & np.isfinite(maps["phi"])
                if threshold > 0 and "anisotropy" in maps:
                    ok &= maps["anisotropy"] >= threshold
                v = directions_from_angles(maps["theta"][ok], maps["phi"][ok])
                return elastic.from_directions(m, v, frame=frame)

        else:
            sx, sy = self.std_x.value(), self.std_y.value()
            label = f"Gaussian tilts, std {sx:g}° in x, {sy:g}° in y"

            def compute(progress=None):
                return elastic.from_directions(m, gaussian_directions(sx, sy), frame=frame)

        self.window.run_in_thread(compute, lambda r: self._show(r, m, label), "Elastic")

    def _show(self, r: elastic.ElasticResult, m, label: str) -> None:
        self.result, self._ud_values, self._label = r, self._ud(m), label
        for row, key in enumerate(self.ROWS):
            values = (self._ud_values[row], getattr(r.voigt, key), getattr(r.reuss, key))
            for c, v in enumerate(values):
                text = f"{v:.4f}" if key.startswith("nu") else f"{v:,.0f}"
                self.table.setItem(row, c, QTableWidgetItem(text))
        f = r.frame
        self.info.setText(
            f"{m.name}; {label}; {r.n_voxels:,} directions.<br>"
            f"Frame axis 1 (z, y, x) = ({f[0][0]:.4f}, {f[0][1]:.4f}, {f[0][2]:.4f})"
        )

    def save_csv(self) -> None:
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save CSV", str(Path.home() / "elastic.csv"), "CSV (*.csv)"
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["# " + self.info.text().replace("<br>", " ")])
            w.writerow(["property", "ud_ply", "voigt", "reuss"])
            for row, key in enumerate(self.ROWS):
                w.writerow(
                    [
                        key,
                        self._ud_values[row],
                        getattr(self.result.voigt, key),
                        getattr(self.result.reuss, key),
                    ]
                )


# --- Compressive strength ---------------------------------------------------------------------


class StrengthTab(QWidget):
    def __init__(self, window: CompositesWindow):
        super().__init__()
        self.window = window
        self.runs: list[dict] = []
        self.source = _Source(
            window.state, lambda r: bool(set(_MAP_LABELS) & set(r.maps.maps)), "Misalignment"
        )
        self.mean = _spin(-20.0, 20.0, 0.0, 3, " °")
        self.std = _spin(0.0, 10.0, 1.5, 3, " °")
        sf = QFormLayout(self.source.specified_box)
        sf.setContentsMargins(18, 0, 0, 0)
        sf.addRow("Mean", self.mean)
        sf.addRow("Std", self.std)
        sf.addRow(QLabel("<span style='color:gray'>Gaussian misalignment</span>"))
        self.map = QComboBox()
        self.source.result_form.addRow("Map", self.map)
        self.source.result.currentIndexChanged.connect(self._maps)
        self._maps()

        d = compressive_strength.Settings()
        self.max_tau = _spin(10.0, 2000.0, d.max_shear_stress, 1, " MPa")
        self.tau_step = _spin(0.001, 1.0, d.shear_stress_step, 3, " MPa")
        self.max_strain = _spin(0.1, 20.0, 100 * d.max_strain, 2, " %")
        self.max_angle = _spin(1.0, 90.0, d.max_angle, 1, " °")
        self.angle_step = _spin(0.01, 1.0, d.angle_step, 2, " °")
        adv = QGroupBox("Discretisation")
        af = QFormLayout(adv)
        af.addRow("Max shear stress", self.max_tau)
        af.addRow("Shear stress step", self.tau_step)
        af.addRow("Max strain", self.max_strain)
        af.addRow("Max angle", self.max_angle)
        af.addRow("Angle step", self.angle_step)
        run = QPushButton("Run")
        run.clicked.connect(self.run)

        self.list = QTreeWidget()
        self.list.setColumnCount(3)
        self.list.setHeaderLabels(["Run", "Compressive strength [MPa]", "Strain at peak [%]"])
        self.list.setRootIsDecorated(False)
        self.list.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.list.itemChanged.connect(lambda *_: self._shown_changed())
        delete = QPushButton("Delete")
        delete.clicked.connect(self.delete_selected)
        self.plot = PlotPanel(self._render)
        save_fig = QPushButton("Save figure...")
        save_fig.clicked.connect(lambda: self.plot.save_figure("compressive_strength"))
        save_csv = QPushButton("Save CSV...")
        save_csv.clicked.connect(self.save_csv)

        left = QVBoxLayout()
        left.addWidget(self.source)
        left.addWidget(adv)
        left.addWidget(run)
        left.addStretch(1)
        right = QVBoxLayout()
        right.addWidget(self.plot, 3)
        right.addWidget(self.list, 1)
        row = QHBoxLayout()
        row.addWidget(delete)
        row.addStretch(1)
        row.addWidget(save_fig)
        row.addWidget(save_csv)
        right.addLayout(row)
        layout = QHBoxLayout(self)
        layout.addLayout(left)
        layout.addLayout(right, 1)
        self.plot.redraw()

    def _maps(self) -> None:
        layer = self.source.layer()
        self.map.clear()
        if layer is None:
            return
        for key, label in _MAP_LABELS.items():
            if key in layer.maps.maps:
                self.map.addItem(label, key)

    def settings(self) -> compressive_strength.Settings:
        return compressive_strength.Settings(
            max_shear_stress=self.max_tau.value(),
            shear_stress_step=self.tau_step.value(),
            max_strain=self.max_strain.value() / 100.0,
            max_angle=self.max_angle.value(),
            angle_step=self.angle_step.value(),
        )

    def run(self) -> None:
        m = self.window.material()
        s = self.settings()
        if self.source.use_result() and self.map.currentData():
            layer, key = self.source.layer(), self.map.currentData()
            angles = layer.maps.maps[key]
            label = f"{m.name} · {layer.name} · {_MAP_LABELS[key]}"
            color = layer.color

            def compute(progress=None):
                return compressive_strength.from_angles(
                    m, angles, mask=np.isfinite(angles), settings=s
                )

        else:
            mean, std = self.mean.value(), self.std.value()
            label = f"{m.name} · Gaussian {mean:g} ± {std:g}°"
            color = _CYCLE[len(self.runs) % len(_CYCLE)]

            def compute(progress=None):
                return compressive_strength.from_gaussian(m, mean, std, settings=s)

        def done(r):
            # a peak on the last strain point is the end of the grid, not a maximum
            at_end = abs(r.ultimate_strain) >= 0.999 * s.max_strain
            self.runs.append(
                {"label": label, "color": color, "result": r, "shown": True, "at_end": at_end}
            )
            self._fill()
            if at_end:
                QMessageBox.warning(
                    self,
                    "Compressive strength",
                    "The stress still rises at the end of the strain grid: the value shown is "
                    "not a maximum. Raise Max strain and run again.",
                )

        self.window.run_in_thread(compute, done, "Compressive strength")

    def _fill(self) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for run in self.runs:
            r = run["result"]
            mark = "  (end of grid)" if run.get("at_end") else ""
            item = QTreeWidgetItem(
                [run["label"], f"{-r.strength:.1f}{mark}", f"{-100 * r.ultimate_strain:.3f}"]
            )
            if mark:
                item.setToolTip(1, "Not a maximum: the stress still rises. Raise Max strain.")
            item.setIcon(0, _swatch(run["color"]))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                0, Qt.CheckState.Checked if run["shown"] else Qt.CheckState.Unchecked
            )
            self.list.addTopLevelItem(item)
        self.list.blockSignals(False)
        self.plot.redraw()

    def _shown_changed(self) -> None:
        for i, run in enumerate(self.runs):
            run["shown"] = self.list.topLevelItem(i).checkState(0) == Qt.CheckState.Checked
        self.plot.redraw()

    def delete_selected(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        del self.runs[self.list.indexOfTopLevelItem(item)]
        self._fill()

    def _render(self, fig) -> None:
        ax = fig.add_subplot()
        shown = [r for r in self.runs if r["shown"]]
        if not shown:
            ax.set_axis_off()
            ax.text(
                0.5,
                0.5,
                "Run to draw the stress–strain curve",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color=fs.PALETTE["grey"],
            )
            return
        top = 0.0
        for run in shown:
            r = run["result"]
            eps, sig = -100 * r.strain, -r.stress
            ax.plot(eps, sig, color=run["color"], lw=2.2, label=run["label"], zorder=3)
            # the maximum, as the papers mark it: white fill, the curve's colour as edge
            ax.plot(
                -100 * r.ultimate_strain,
                -r.strength,
                "o",
                mfc="white",
                mec=run["color"],
                mew=1.8,
                ms=9.0,
                zorder=5,
                clip_on=False,
            )
            top = max(top, float(np.nanmax(sig)))
        ax.set_xlim(0.0, None)
        ax.set_ylim(0.0, 1.1 * top)
        ax.set_xlabel(r"Compressive strain  $\varepsilon$  [%]")
        ax.set_ylabel(r"Compressive stress  $\sigma$  [MPa]")
        fs.simple_legend(ax, loc="lower right")

    def save_csv(self) -> None:
        shown = [r for r in self.runs if r["shown"]]
        if not shown:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save CSV", str(Path.home() / "compressive_strength.csv"), "CSV (*.csv)"
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["run", "strength_MPa", "ultimate_strain_pct"])
            for run in shown:
                r = run["result"]
                w.writerow([run["label"], -r.strength, -100 * r.ultimate_strain])
            w.writerow([])
            w.writerow(["run", "strain_pct", "stress_MPa"])
            for run in shown:
                r = run["result"]
                for e, s in zip(-100 * r.strain, -r.stress, strict=True):
                    w.writerow([run["label"], f"{e:.6g}", f"{s:.6g}"])


# --- Bending strength -------------------------------------------------------------------------

_PHI_MAPS = {"tilt_x": "Tilt in x", "tilt_y": "Tilt in y", "angle": "Angle to reference"}
_PROFILE = {
    "stress": (r"Axial stress  $\sigma_x$  [MPa]", 1.0),
    "gamma": (r"Fibre rotation  $\gamma$  [deg]", 180.0 / np.pi),
    "mode": (r"Kink mode  $A$  [$-$]", 1.0),
}


def misalignment_std(values: np.ndarray) -> float:
    """Standard deviation of a misalignment map about its own mean (deg), NaN ignored.

    As in the papers: the region's mean is the measuring frame's zero, not waviness.
    """
    v = values[np.isfinite(values)].astype(np.float64)
    if v.size == 0:
        raise ValueError("the map holds no value")
    return float(v.std())


def seed_thickness(kappa: float, eps0: float) -> float:
    """A UD thickness whose bending kink lies near ``kappa`` (the NSM's starting state)."""
    return float(np.clip(2.0 * 1.2 * abs(eps0) / kappa, 0.2, 20.0))


class BendingTab(QWidget):
    """Kink initiation in bending, against the uniform-compression (BF) kink."""

    def __init__(self, window: CompositesWindow):
        super().__init__()
        self.window = window
        self.runs: list[dict] = []

        # phi0
        self.source = _Source(
            window.state, lambda r: bool(set(_PHI_MAPS) & set(r.maps.maps)), "Misalignment φ0"
        )
        self.phi0 = _spin(0.0, 20.0, 1.5, 3, " °")
        sf = QFormLayout(self.source.specified_box)
        sf.setContentsMargins(18, 0, 0, 0)
        sf.addRow("φ0", self.phi0)
        self.phi_map = QComboBox()
        self.phi_value = QLabel()
        self.source.result_form.addRow("Map", self.phi_map)
        self.source.result_form.addRow("φ0 = std", self.phi_value)
        self.source.result.currentIndexChanged.connect(self._maps)
        self.phi_map.currentIndexChanged.connect(self._phi_from_result)
        self._maps()

        # load case
        self.by_thickness = QRadioButton("Beam thickness (GKM)")
        self.by_gradient = QRadioButton("Strain gradient κ (NSM, UD)")
        group = QButtonGroup(self)
        group.addButton(self.by_thickness)
        group.addButton(self.by_gradient)
        self.by_thickness.setChecked(True)
        self.ud = QRadioButton("UD")
        self.laminate = QRadioButton("Layup (compressed face first)")
        g2 = QButtonGroup(self)
        g2.addButton(self.ud)
        g2.addButton(self.laminate)
        self.ud.setChecked(True)
        self.thickness = _spin(0.01, 100.0, 4.0, 3, " mm")
        self.layup = QTableWidget(3, 2)
        self.layup.setHorizontalHeaderLabels(["Angle [°]", "Thickness [mm]"])
        self.layup.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for r, (a, h) in enumerate(((0, 0.393), (90, 0.131), (0, 3.476))):
            self.layup.setItem(r, 0, QTableWidgetItem(f"{a:g}"))
            self.layup.setItem(r, 1, QTableWidgetItem(f"{h:g}"))
        self.layup.setMaximumHeight(140)
        add_ply, del_ply = QPushButton("Add ply"), QPushButton("Remove ply")
        add_ply.clicked.connect(lambda: self.layup.insertRow(self.layup.rowCount()))
        del_ply.clicked.connect(self._remove_ply)
        self.kappa = _spin(1e-5, 10.0, 0.01, 5, " 1/mm")
        self.kappa_ue = QLabel()
        self.kappa.valueChanged.connect(lambda v: self.kappa_ue.setText(f"= {v * 1e6:,.0f} µε/mm"))
        self.kappa.valueChanged.emit(self.kappa.value())

        load = QGroupBox("Load case")
        lv = QVBoxLayout(load)
        lv.addWidget(self.by_thickness)
        self.thick_box = QWidget()
        tv = QVBoxLayout(self.thick_box)
        tv.setContentsMargins(18, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(self.ud)
        row.addWidget(self.thickness)
        tv.addLayout(row)
        tv.addWidget(self.laminate)
        tv.addWidget(self.layup)
        prow = QHBoxLayout()
        prow.addWidget(add_ply)
        prow.addWidget(del_ply)
        tv.addLayout(prow)
        lv.addWidget(self.thick_box)
        lv.addWidget(self.by_gradient)
        self.grad_box = QWidget()
        gf = QFormLayout(self.grad_box)
        gf.setContentsMargins(18, 0, 0, 0)
        gf.addRow("κ", self.kappa)
        gf.addRow("", self.kappa_ue)
        lv.addWidget(self.grad_box)
        for b in (self.by_thickness, self.ud):
            b.toggled.connect(self._modes)

        # numerical settings of the GKM
        d = gkm.Settings()
        self.n_nodes = _ispin(101, 20001, d.n_nodes)
        self.n_w = _ispin(4, 200, d.n_w)
        self.w_min = _spin(1e-4, 10.0, d.w_min, 4, " mm")
        self.w_max = _spin(1e-3, 100.0, d.w_max, 3, " mm")
        self.n_kappa = _ispin(10, 5000, d.n_kappa)
        self.max_strain = _spin(0.1, 20.0, 100 * d.max_strain, 2, " %")
        adv = QGroupBox("GKM settings")
        af = QFormLayout(adv)
        af.addRow("Nodes", self.n_nodes)
        af.addRow("Mode lengths", self.n_w)
        af.addRow("Shortest w", self.w_min)
        af.addRow("Longest w", self.w_max)
        af.addRow("Curvature steps", self.n_kappa)
        af.addRow("Max strain", self.max_strain)
        run = QPushButton("Run")
        run.clicked.connect(self.run)

        # results
        self.list = QTreeWidget()
        self.list.setHeaderLabels(
            ["Run", "ε_s [%]", "σ_s [MPa]", "κ [1/mm]", "ε_s / ε_BF", "σ_s / σ_BF"]
        )
        self.list.setRootIsDecorated(False)
        self.list.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.list.itemChanged.connect(lambda *_: self._shown_changed())
        self.list.currentItemChanged.connect(lambda *_: self._details())
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.quantity = QComboBox()
        self.quantity.addItem("Axial stress", "stress")
        self.quantity.addItem("Fibre rotation", "gamma")
        self.quantity.addItem("Kink mode", "mode")
        self.quantity.currentIndexChanged.connect(lambda: self.plot.redraw())
        delete = QPushButton("Delete")
        delete.clicked.connect(self.delete_selected)
        self.plot = PlotPanel(self._render)
        save_fig = QPushButton("Save figure...")
        save_fig.clicked.connect(lambda: self.plot.save_figure("bending_strength"))
        save_csv = QPushButton("Save CSV...")
        save_csv.clicked.connect(self.save_csv)

        left = QVBoxLayout()
        left.addWidget(self.source)
        left.addWidget(load)
        left.addWidget(adv)
        left.addWidget(run)
        left.addStretch(1)
        left_w = QWidget()
        left_w.setLayout(left)
        left_w.setMaximumWidth(380)
        top = QHBoxLayout()
        top.addWidget(QLabel("Through the thickness:"))
        top.addWidget(self.quantity)
        top.addStretch(1)
        right = QVBoxLayout()
        right.addLayout(top)
        right.addWidget(self.plot, 3)
        right.addWidget(self.list, 1)
        right.addWidget(self.details)
        brow = QHBoxLayout()
        brow.addWidget(delete)
        brow.addStretch(1)
        brow.addWidget(save_fig)
        brow.addWidget(save_csv)
        right.addLayout(brow)
        layout = QHBoxLayout(self)
        layout.addWidget(left_w)
        layout.addLayout(right, 1)
        self._modes()
        self.plot.redraw()

    # --- inputs -------------------------------------------------------------------------

    def _remove_ply(self) -> None:
        """Remove ply: the selected row, or the last when none is selected."""
        row = self.layup.currentRow()
        if row < 0:
            row = self.layup.rowCount() - 1
        if row >= 0:
            self.layup.removeRow(row)

    def _modes(self) -> None:
        thick = self.by_thickness.isChecked()
        self.thick_box.setEnabled(thick)
        self.grad_box.setEnabled(not thick)
        self.thickness.setEnabled(self.ud.isChecked())
        self.layup.setEnabled(not self.ud.isChecked())

    def _maps(self) -> None:
        layer = self.source.layer()
        self.phi_map.blockSignals(True)
        self.phi_map.clear()
        if layer is not None:
            for key, label in _PHI_MAPS.items():
                if key in layer.maps.maps:
                    self.phi_map.addItem(label, key)
        self.phi_map.blockSignals(False)
        self._phi_from_result()

    def _phi_from_result(self) -> None:
        layer, key = self.source.layer(), self.phi_map.currentData()
        if layer is None or key is None:
            self.phi_value.setText("")
            return
        self.phi_value.setText(f"{misalignment_std(layer.maps.maps[key]):.4f}°")

    def _phi0(self) -> tuple[float, str]:
        if self.source.use_result() and self.phi_map.currentData():
            layer, key = self.source.layer(), self.phi_map.currentData()
            phi = misalignment_std(layer.maps.maps[key])
            return phi, f"φ0 {phi:.3f}° (std of {_PHI_MAPS[key].lower()}, {layer.name})"
        return self.phi0.value(), f"φ0 {self.phi0.value():g}°"

    def _layup(self) -> list[tuple[float, float]]:
        plies = []
        for r in range(self.layup.rowCount()):
            a, h = self.layup.item(r, 0), self.layup.item(r, 1)
            if a is None or h is None or not a.text().strip() or not h.text().strip():
                continue
            plies.append((float(a.text()), float(h.text())))
        if not plies:
            raise ValueError("the layup has no ply")
        return plies

    def settings(self) -> gkm.Settings:
        return gkm.Settings(
            n_nodes=self.n_nodes.value(),
            w_min=self.w_min.value(),
            w_max=self.w_max.value(),
            n_w=self.n_w.value(),
            n_kappa=self.n_kappa.value(),
            max_strain=self.max_strain.value() / 100.0,
        )

    # --- running ------------------------------------------------------------------------

    def run(self) -> None:
        m = self.window.material()
        s = self.settings()
        try:
            phi0, phi_label = self._phi0()
            layup = None if self.ud.isChecked() else self._layup()
        except ValueError as exc:
            QMessageBox.warning(self, "Bending strength", str(exc))
            return
        thick = self.by_thickness.isChecked()
        h = self.thickness.value()
        kappa = self.kappa.value()
        if thick:
            beam = (
                f"UD {h:g} mm"
                if layup is None
                else (
                    "["
                    + "/".join(f"{a:g}" for a, _ in layup)
                    + f"] {sum(t for _, t in layup):g} mm"
                )
            )
        else:
            beam = f"κ {kappa:g} 1/mm"
        label = f"{m.name} · {beam} · {phi_label.split(' (')[0]}"

        def compute(progress=None):
            bf = gkm.compress(m, phi0, s)
            if thick:
                b = gkm.bend(
                    m,
                    phi0,
                    thickness=None if layup else h,
                    layup=layup,
                    settings=s,
                    progress=progress,
                )
                return {
                    "model": "GKM",
                    "bf": bf,
                    "result": b,
                    "eps": b.strain_s,
                    "sig": b.stress_s,
                    "kappa": b.kappa,
                    "profile": (b.depth, b.stress, b.gamma, b.mode),
                }
            seed = gkm.bend(
                m, phi0, thickness=seed_thickness(kappa, bf.strain), settings=s, progress=progress
            )
            r = nsm.solve(m, kappa, phi0, seed)
            depth = np.linspace(0.0, 6.0 * r.ell, 300)
            p = nsm.profile(r, depth)
            return {
                "model": "NSM",
                "bf": bf,
                "result": r,
                "eps": r.strain_s,
                "sig": r.stress_s,
                "kappa": r.kappa,
                "profile": (p.depth, p.stress, p.gamma, p.mode),
            }

        def done(out):
            out.update(
                label=label,
                phi0=phi0,
                phi_label=phi_label,
                shown=True,
                color=_CYCLE[len(self.runs) % len(_CYCLE)],
                material=m.name,
            )
            self.runs.append(out)
            self._fill(select=len(self.runs) - 1)

        self.window.run_in_thread(compute, done, "Bending strength")

    # --- results ------------------------------------------------------------------------

    def _fill(self, select: int | None = None) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for run in self.runs:
            bf = run["bf"]
            item = QTreeWidgetItem(
                [
                    run["label"],
                    f"{-100 * run['eps']:.3f}",
                    f"{-run['sig']:.0f}",
                    f"{run['kappa']:.5g}",
                    f"{run['eps'] / bf.strain:.3f}",
                    f"{run['sig'] / bf.stress:.3f}",
                ]
            )
            item.setIcon(0, _swatch(run["color"]))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                0, Qt.CheckState.Checked if run["shown"] else Qt.CheckState.Unchecked
            )
            self.list.addTopLevelItem(item)
        if select is not None and self.runs:
            self.list.setCurrentItem(self.list.topLevelItem(select))
        self.list.blockSignals(False)
        self._details()
        self.plot.redraw()

    def _details(self) -> None:
        item = self.list.currentItem()
        if item is None:
            self.details.setText("")
            return
        run = self.runs[self.list.indexOfTopLevelItem(item)]
        bf, r = run["bf"], run["result"]
        inc_e = 100 * (run["eps"] / bf.strain - 1.0)
        inc_s = 100 * (run["sig"] / bf.stress - 1.0)
        if run["model"] == "GKM":
            extra = (
                f"mode length w* {r.mode_length:.4g} mm, neutral axis {r.neutral_axis:.4g} mm "
                f"from the compressed face"
            )
        else:
            extra = f"mode length w* {r.mode_length:.4g} mm, depth scale ℓ {r.ell:.4g} mm"
        self.details.setText(
            f"<b>{run['label']}</b> ({run['model']}); {run['phi_label']}<br>"
            f"Bending: ε_s {-100 * run['eps']:.3f} %, σ_s {-run['sig']:.0f} MPa, "
            f"κ {run['kappa']:.5g} 1/mm ({run['kappa'] * 1e6:,.0f} µε/mm); {extra}<br>"
            f"Uniform compression (BF): ε {-100 * bf.strain:.3f} %, σ {-bf.stress:.0f} MPa<br>"
            f"<b>Increase over BF: strain {inc_e:+.1f} %, stress {inc_s:+.1f} %</b>"
        )

    def _shown_changed(self) -> None:
        for i, run in enumerate(self.runs):
            run["shown"] = self.list.topLevelItem(i).checkState(0) == Qt.CheckState.Checked
        self.plot.redraw()

    def delete_selected(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        del self.runs[self.list.indexOfTopLevelItem(item)]
        self._fill()

    def _render(self, fig) -> None:
        ax = fig.add_subplot()
        shown = [r for r in self.runs if r["shown"]]
        if not shown:
            ax.set_axis_off()
            ax.text(
                0.5,
                0.5,
                "Run to draw the fields through the thickness",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color=fs.PALETTE["grey"],
            )
            return
        key = self.quantity.currentData()
        label, scale = _PROFILE[key]
        column = {"stress": 1, "gamma": 2, "mode": 3}[key]
        deepest = 0.0
        for run in shown:
            depth, values = run["profile"][0], run["profile"][column]
            ls = "-" if run["model"] == "GKM" else (0, (5, 3))
            ax.plot(scale * values, depth, color=run["color"], lw=2.2, ls=ls, label=run["label"])
            deepest = max(deepest, float(depth[-1]))
        if key == "stress":
            ax.axvline(0.0, color=fs.PALETTE["grey_fill"], lw=0.8, zorder=1)
        ax.set_ylim(deepest, 0.0)  # depth downwards from the compressed face
        ax.set_xlabel(label)
        ax.set_ylabel(r"Depth  $\zeta$  [mm]")  # from the compressed face, as in the docs
        fs.simple_legend(ax, loc="lower right")

    def save_csv(self) -> None:
        shown = [r for r in self.runs if r["shown"]]
        if not shown:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save CSV", str(Path.home() / "bending_strength.csv"), "CSV (*.csv)"
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "run",
                    "model",
                    "phi0_deg",
                    "eps_s_pct",
                    "sigma_s_MPa",
                    "kappa_per_mm",
                    "eps_bf_pct",
                    "sigma_bf_MPa",
                    "eps_ratio",
                    "sigma_ratio",
                ]
            )
            for run in shown:
                bf = run["bf"]
                w.writerow(
                    [
                        run["label"],
                        run["model"],
                        run["phi0"],
                        -100 * run["eps"],
                        -run["sig"],
                        run["kappa"],
                        -100 * bf.strain,
                        -bf.stress,
                        run["eps"] / bf.strain,
                        run["sig"] / bf.stress,
                    ]
                )
            w.writerow([])
            w.writerow(["run", "depth_mm", "stress_MPa", "gamma_rad", "mode"])
            for run in shown:
                for row in zip(*run["profile"], strict=True):
                    w.writerow([run["label"], *(f"{v:.6g}" for v in row)])


# --- the window -------------------------------------------------------------------------------


class CompositesWindow(QMainWindow):
    """The composites plugin; call :meth:`refresh_results` when the results change."""

    def __init__(self, state: ViewerState, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowTitle("inspection: composites")
        self.resize(1100, 720)
        self.state = state
        self._thread = self._worker = None

        self.materials = QComboBox()
        self.materials.currentIndexChanged.connect(self._material_changed)
        self.busy = QLabel()
        self.busy.setStyleSheet("color: gray")
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(240)
        self.progress.setVisible(False)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setVisible(False)
        self.stop_button.clicked.connect(self._stop)
        top = QHBoxLayout()
        top.addWidget(QLabel("Material"))
        top.addWidget(self.materials)
        top.addStretch(1)
        top.addWidget(self.busy)
        top.addWidget(self.progress)
        top.addWidget(self.stop_button)

        self.material_tab = MaterialTab(self)
        self.elastic_tab = ElasticTab(self)
        self.strength_tab = StrengthTab(self)
        self.bending_tab = BendingTab(self)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.material_tab, "Material")
        self.tabs.addTab(self.elastic_tab, "Elastic")
        self.tabs.addTab(self.strength_tab, "Compressive strength")
        self.tabs.addTab(self.bending_tab, "Bending strength")

        central = QWidget()
        v = QVBoxLayout(central)
        v.addLayout(top)
        v.addWidget(self.tabs, 1)
        self.setCentralWidget(central)
        self.reload_materials()

    # --- materials --------------------------------------------------------------------

    def reload_materials(self, select: str | None = None) -> None:
        current = select or self.material_name()
        self.materials.blockSignals(True)
        self.materials.clear()
        for name in M.list_materials():
            self.materials.addItem(f"{name}  (user)" if M.is_user(name) else name, name)
        i = self.materials.findData(current) if current else -1
        self.materials.setCurrentIndex(max(i, 0))
        self.materials.blockSignals(False)
        self._material_changed()

    def material_name(self) -> str | None:
        return self.materials.currentData()

    def material(self) -> M.Material:
        return M.load(self.material_name())

    def _material_changed(self) -> None:
        if self.material_name():
            self.material_tab.show_material(self.material_name())

    # --- results and threads -----------------------------------------------------------

    def refresh_results(self) -> None:
        self.elastic_tab.source.refresh()
        self.strength_tab.source.refresh()
        self.strength_tab._maps()
        self.bending_tab.source.refresh()
        self.bending_tab._maps()

    def run_in_thread(self, compute, done, what: str) -> None:
        """Run ``compute(progress)`` off the GUI thread, then ``done(result)``."""
        if self._thread is not None:
            QMessageBox.information(self, what, "Another computation is running.")
            return
        self.busy.setText(f"{what}: computing...")
        self.tabs.setEnabled(False)
        self.progress.setRange(0, 0)  # busy until the first report
        self.progress.setVisible(True)
        self.stop_button.setVisible(True)
        thread, worker = start_read(self, compute, 0, "")

        def finish():
            thread.wait()
            self._thread = self._worker = None
            self.busy.setText("")
            self.progress.setVisible(False)
            self.stop_button.setVisible(False)
            self.tabs.setEnabled(True)

        def stopped():
            finish()
            self.busy.setText(f"{what}: stopped")

        def ok(result):
            finish()
            done(result)

        def failed(message):
            finish()
            QMessageBox.critical(self, what, message)

        # the worker's signals go to methods of this window, so they run in the GUI
        # thread (a plain closure connected directly would run in the worker's)
        self._slots = (ok, failed, stopped)
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.progressed.connect(self._on_progress)
        # keep the worker referenced: a QObject only a local name holds is collected when
        # this method returns, and the thread then has nothing to run
        self._thread, self._worker = thread, worker
        thread.start()

    def _on_done(self, result) -> None:
        self._slots[0](result)

    def _on_failed(self, message: str) -> None:
        self._slots[1](message)

    def _on_cancelled(self) -> None:
        self._slots[2]()

    def _on_progress(self, done: int, total: int) -> None:
        self.progress.setRange(0, total)
        self.progress.setValue(done)

    def _stop(self) -> None:
        if self._worker is not None:
            self._worker.stop = True  # stops at the next progress report
