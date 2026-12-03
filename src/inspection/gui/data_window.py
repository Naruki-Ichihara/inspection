"""Data window: histograms of the orientation results, beside the main window.

The main window shows the results in 3D; this one plots their distributions. Tick the
results to compare; they are drawn over each other in their region's colour:

* Histogram: one map (θ, φ, tilts, angle, anisotropy) as step lines;
* Tilt x vs tilt y: density contours of the 2D tilt distribution;
* Azimuth φ: a rose diagram, clockwise like the image (y points down);
* Pole figure: density contours of the directions in a Lambert equal-area projection
  about z, oriented like a z slice (x right, y down), with each mean direction marked.

A kind of plot uses only the results that hold the maps it needs.
"""

from __future__ import annotations

import csv
from collections import OrderedDict
from pathlib import Path

import matplotlib
import matplotlib.patches
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from inspection.gui import figstyle as fs
from inspection.gui import histograms as H
from inspection.gui.results import LABELS, ResultLayer
from inspection.gui.state import ViewerState

__all__ = ["DataWindow"]

NORMS = {"density": "Probability density", "count": "Count", "percent": "Percent"}
_DELAY_MS = 250  # redraw this long after the last change of a control
_CACHE_SIZE = 64  # histograms kept (each is small: bins or bins² numbers)

# axis labels as in the papers: symbols in maths, units in square brackets
AXIS = {
    "theta": r"Polar angle  $\theta$  [deg]",
    "phi": r"Azimuth  $\phi$  [deg]",
    "tilt_x": r"Tilt in $x$  [deg]",
    "tilt_y": r"Tilt in $y$  [deg]",
    "angle": r"Angle to reference  [deg]",
    "anisotropy": r"Anisotropy  [$-$]",
}
_DENSITY_UNIT = {"anisotropy": r"[$-$]"}
_Y = {"count": "Count  [voxels]", "percent": r"Share  [%]"}
LINE_WIDTH = 1.6  # the per-ROI curves of fig_orientation
EXPORT_SIZES = {
    "As drawn in the papers (7 x 5.8 in)": None,
    "Single column, print sizes (90 mm)": fs.WIDTHS["single"],
    "Double column, print sizes (190 mm)": fs.WIDTHS["double"],
}


def _y_label(norm: str, name: str = "") -> str:
    if norm == "density":
        return f"Probability density  {_DENSITY_UNIT.get(name, '[1/deg]')}"
    return _Y[norm]


def _swatch(color: str) -> QIcon:
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor(color))
    return QIcon(pixmap)


class DataWindow(QMainWindow):
    """Histograms of ``state.results``; call :meth:`refresh_results` when they change."""

    def __init__(self, state: ViewerState, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowTitle("inspection: data")
        self.resize(1000, 640)
        self.state = state
        self._excluded: set[int] = set()  # ids of results unticked here
        # counts per (result, plot settings): one pass over the voxels is the slow part
        self._cache: OrderedDict = OrderedDict()
        # redraw once the controls have been still for a moment, not on every step
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(_DELAY_MS)
        self._timer.timeout.connect(self.redraw)
        self._data: list[tuple[str, list[str], list[np.ndarray]]] = []  # for CSV

        # results to plot
        self.list = QTreeWidget()
        self.list.setHeaderHidden(True)
        self.list.setRootIsDecorated(False)
        self.list.itemChanged.connect(self._on_item_changed)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(QLabel("Results"))
        lv.addWidget(self.list)

        # controls
        self.kind = QComboBox()
        for key, label in H.KINDS.items():
            self.kind.addItem(label, key)
        self.quantity = QComboBox()
        self.bins = QSpinBox()
        self.bins.setRange(4, 1000)
        self.bins.setValue(90)
        self.lo, self.hi = QDoubleSpinBox(), QDoubleSpinBox()
        for s in (self.lo, self.hi):
            s.setRange(-360.0, 360.0)
            s.setDecimals(1)
            s.setKeyboardTracking(False)
        self.range_label = QLabel("Range")
        self.auto = QPushButton("Auto")
        self.auto.clicked.connect(self._auto_range)
        self.norm = QComboBox()
        for key, label in NORMS.items():
            self.norm.addItem(label, key)
        save_png = QPushButton("Save figure...")
        save_png.clicked.connect(self.save_figure)
        save_csv = QPushButton("Save CSV...")
        save_csv.clicked.connect(self.save_csv)
        self.note = QLabel()
        self.note.setStyleSheet("color: gray")

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Plot"))
        row1.addWidget(self.kind)
        row1.addWidget(self.quantity)
        row1.addWidget(QLabel("Bins"))
        row1.addWidget(self.bins)
        row1.addWidget(QLabel("Normalise"))
        row1.addWidget(self.norm)
        row1.addStretch(1)
        row2 = QHBoxLayout()
        row2.addWidget(self.range_label)
        row2.addWidget(self.lo)
        row2.addWidget(self.hi)
        row2.addWidget(self.auto)
        row2.addStretch(1)
        row2.addWidget(save_png)
        row2.addWidget(save_csv)

        with matplotlib.rc_context(fs.RC):
            self.figure = Figure(figsize=fs.SIZE, dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        toolbar = NavigationToolbar2QT(self.canvas, self)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addLayout(row1)
        rv.addLayout(row2)
        rv.addWidget(toolbar)
        rv.addWidget(self.canvas, 1)
        rv.addWidget(self.note)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([260, 740])
        self.setCentralWidget(split)

        for w in (self.kind, self.quantity, self.norm):
            w.currentIndexChanged.connect(self._controls_changed)
        for w in (self.bins, self.lo, self.hi):
            w.valueChanged.connect(self.schedule)
        self.refresh_results()

    # --- results ------------------------------------------------------------------------

    def _orientation(self) -> list[ResultLayer]:
        """The orientation results (segmentations have no maps to plot)."""
        return [r for r in self.state.results if isinstance(r, ResultLayer)]

    def _results(self) -> list[ResultLayer]:
        return [r for r in self._orientation() if id(r) not in self._excluded]

    def refresh_results(self) -> None:
        """Rebuild the list after results were added, removed or renamed."""
        key = tuple((id(r), r.name, r.color) for r in self._orientation())
        if key == getattr(self, "_listed", None):
            return  # only the 3D display changed: nothing to redraw here
        self._listed = key
        alive = {id(r) for r in self._orientation()}
        self._excluded &= alive
        for key in [k for k in self._cache if k[0] not in alive]:
            del self._cache[key]  # ids can be reused once a result is deleted
        self.list.blockSignals(True)
        self.list.clear()
        for r in self._orientation():
            item = QTreeWidgetItem([r.name])
            item.setIcon(0, _swatch(r.color))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            checked = id(r) not in self._excluded
            item.setCheckState(0, Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            item.setToolTip(0, ", ".join(LABELS[n] for n in r.maps.maps))
            self.list.addTopLevelItem(item)
        self.list.blockSignals(False)
        self._controls_changed()

    def _on_item_changed(self, item: QTreeWidgetItem, _column: int) -> None:
        r = self._orientation()[self.list.indexOfTopLevelItem(item)]
        if item.checkState(0) == Qt.CheckState.Checked:
            self._excluded.discard(id(r))
        else:
            self._excluded.add(id(r))
        self._controls_changed()  # schedules the redraw

    # --- controls -----------------------------------------------------------------------

    def _controls_changed(self) -> None:
        kind = self.kind.currentData()
        names = []
        for r in self._results():
            names += [n for n in r.maps.maps if n not in names]
        self.quantity.blockSignals(True)
        current = self.quantity.currentData()
        self.quantity.clear()
        for n in names:
            self.quantity.addItem(LABELS[n], n)
        if current in names:
            self.quantity.setCurrentIndex(names.index(current))
        self.quantity.blockSignals(False)
        self.quantity.setVisible(kind == "hist1d")
        self.range_label.setText(
            {"hist1d": "Range", "tilt2d": "Tilt reach (°)", "rose": "", "pole": "θ max (°)"}[kind]
        )
        two = kind == "hist1d"
        self.lo.setVisible(two)
        self.hi.setVisible(kind in ("hist1d", "tilt2d", "pole"))
        self.auto.setVisible(kind != "rose")
        self.range_label.setVisible(kind != "rose")
        self._auto_range(redraw=False)
        self.schedule()

    def _stats_range(self, name: str) -> tuple[float, float]:
        lo, hi = np.inf, -np.inf
        for r in self._results():
            if name in r.stats and r.stats[name]["count"]:
                lo = min(lo, r.stats[name]["p5"])
                hi = max(hi, r.stats[name]["p95"])
        return (lo, hi) if lo < hi else (0.0, 90.0)

    def _auto_range(self, redraw: bool = True) -> None:
        kind = self.kind.currentData()
        for s in (self.lo, self.hi):
            s.blockSignals(True)
        if kind == "hist1d" and self.quantity.currentData():
            name = self.quantity.currentData()
            lo, hi = {
                "theta": (0.0, 90.0),
                "phi": (-180.0, 180.0),
                "anisotropy": (0.0, 1.0),
                "angle": (0.0, 90.0),
            }.get(name, (-90.0, 90.0))
            p5, p95 = self._stats_range(name)
            if name in ("theta", "angle"):
                hi = float(np.ceil(min(90.0, 2.0 * p95)))
            elif name in ("tilt_x", "tilt_y"):
                reach = float(np.ceil(2.0 * max(abs(p5), abs(p95), 0.5)))
                lo, hi = -reach, reach
            self.lo.setValue(lo)
            self.hi.setValue(max(hi, lo + 1.0))
        elif kind == "tilt2d":
            p5, p95 = self._stats_range("tilt_x")
            q5, q95 = self._stats_range("tilt_y")
            self.hi.setValue(float(np.ceil(2.0 * max(abs(p5), abs(p95), abs(q5), abs(q95), 0.5))))
        elif kind == "pole":
            _, p95 = self._stats_range("theta")
            self.hi.setValue(float(np.ceil(min(90.0, max(2.0 * p95, 2.0)))))
        for s in (self.lo, self.hi):
            s.blockSignals(False)
        if redraw:
            self.schedule()

    # --- drawing ------------------------------------------------------------------------

    def schedule(self) -> None:
        """Redraw when the controls have been still for a moment."""
        self._timer.start()

    def _counts(self, r: ResultLayer, key: tuple, compute):
        """Cached ``compute()`` for result ``r`` and plot settings ``key``."""
        full = (id(r), *key)
        if full in self._cache:
            self._cache.move_to_end(full)
            return self._cache[full]
        value = compute()
        self._cache[full] = value
        while len(self._cache) > _CACHE_SIZE:
            self._cache.popitem(last=False)
        return value

    def redraw(self) -> None:
        self._timer.stop()
        kind = self.kind.currentData()
        results = [r for r in self._results() if H.available(kind, r.maps.maps)]
        skipped = len(self._results()) - len(results)
        notes = []
        if skipped:
            notes.append(f"{skipped} result(s) left out: they lack the maps this plot needs.")
        if kind in ("tilt2d", "pole"):
            notes.append("Contours at 10, 30, 50, 70 and 90 % of each result's peak.")
        self.note.setText("  ".join(notes))
        self.figure.clear()
        with matplotlib.rc_context(fs.RC):
            self._data = self._render(self.figure)
        self.canvas.draw_idle()

    def _render(self, fig: Figure) -> list:
        """Draw the current plot into ``fig``; returns the plotted data for CSV."""
        kind = self.kind.currentData()
        norm = self.norm.currentData()
        results = [r for r in self._results() if H.available(kind, r.maps.maps)]
        ax = fig.add_subplot(projection="polar" if kind == "rose" else None)
        if not results:
            ax.set_axis_off()
            ax.text(
                0.5,
                0.5,
                "No result to plot",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color=fs.PALETTE["grey"],
            )
            return []
        return getattr(self, f"_draw_{kind}")(ax, results, norm)

    def _draw_hist1d(self, ax, results, norm) -> list:
        name = self.quantity.currentData()
        lo, hi = self.lo.value(), self.hi.value()
        data = []
        if name is None or not hi > lo:
            return data
        for r in results:
            if name not in r.maps.maps:
                continue
            bins = self.bins.value()
            edges, counts, total = self._counts(
                r,
                ("hist1d", name, bins, lo, hi),
                lambda r=r, bins=bins: H.hist1d_counts(r.maps.maps[name], bins, (lo, hi)),
            )
            h = H.normalise(counts, np.diff(edges), total, norm)
            ax.stairs(h, edges, color=r.color, linewidth=LINE_WIDTH, label=r.name, zorder=3)
            data.append((r.name, ["bin_lo", "bin_hi", "value"], [edges[:-1], edges[1:], h]))
        ax.set_xlim(lo, hi)
        ax.set_ylim(bottom=0.0)
        ax.set_xlabel(AXIS[name])
        ax.set_ylabel(_y_label(norm, name))
        fs.simple_legend(ax, loc="upper right")
        return data

    def _draw_tilt2d(self, ax, results, norm) -> list:
        reach = self.hi.value()
        handles, data = [], []
        for r in results:
            bins = self.bins.value()
            edges, counts, total = self._counts(
                r,
                ("tilt2d", bins, reach),
                lambda r=r, bins=bins: H.hist2d_counts(
                    r.maps.maps["tilt_x"], r.maps.maps["tilt_y"], bins, reach
                ),
            )
            h = H.normalise(counts, (edges[1] - edges[0]) ** 2, total, norm)
            centres = 0.5 * (edges[:-1] + edges[1:])
            if h.max() > 0:
                levels = h.max() * np.array([0.1, 0.3, 0.5, 0.7, 0.9])
                ax.contour(
                    centres,
                    centres,
                    h.T,
                    levels=levels,
                    colors=[r.color],
                    linewidths=LINE_WIDTH * 0.75,
                    zorder=3,
                )
            handles.append(Line2D([], [], color=r.color, lw=LINE_WIDTH, label=r.name))
            gx, gy = np.meshgrid(centres, centres, indexing="ij")
            data.append(
                (r.name, ["tilt_x", "tilt_y", "value"], [gx.ravel(), gy.ravel(), h.ravel()])
            )
        ax.axhline(0.0, color=fs.PALETTE["grey_fill"], lw=0.8, zorder=1)
        ax.axvline(0.0, color=fs.PALETTE["grey_fill"], lw=0.8, zorder=1)
        ax.set_xlim(-reach, reach)
        ax.set_ylim(reach, -reach)  # +y downwards, as in the images
        ax.set_aspect("equal")
        ax.set_xlabel(AXIS["tilt_x"])
        ax.set_ylabel(AXIS["tilt_y"])
        fs.simple_legend(ax, handles=handles, loc="upper right")
        return data

    def _draw_rose(self, ax, results, norm) -> list:
        data = []
        for r in results:
            bins = self.bins.value()
            edges, counts, total = self._counts(
                r,
                ("rose", bins),
                lambda r=r, bins=bins: H.hist1d_counts(r.maps.maps["phi"], bins, (-180.0, 180.0)),
            )
            h = H.normalise(counts, np.diff(edges), total, norm)
            t = np.radians(np.repeat(edges, 2)[1:-1])
            radius = np.repeat(h, 2)
            ax.plot(
                np.append(t, t[0]),
                np.append(radius, radius[0]),
                color=r.color,
                lw=LINE_WIDTH,
                label=r.name,
                zorder=3,
            )
            data.append((r.name, ["phi_lo", "phi_hi", "value"], [edges[:-1], edges[1:], h]))
        ax.set_theta_zero_location("E")  # +x to the right
        ax.set_theta_direction(-1)  # +y is down: the azimuth runs clockwise on screen
        ax.set_rlabel_position(67.5)
        ticks = np.arange(-135, 181, 45)  # phi is defined on (-180, 180]
        ax.set_thetagrids(ticks % 360, [f"{v:d}°" if v != 180 else "±180°" for v in ticks])
        ax.grid(color=fs.PALETTE["grey_fill"], lw=0.6)
        ax.tick_params(axis="y", labelsize=12)
        fs.simple_legend(ax, loc="upper left", bbox_to_anchor=(1.05, 1.0))
        ax.text(
            1.05,
            0.0,
            _y_label(norm, "phi").replace("  ", " "),
            transform=ax.transAxes,
            fontsize=12,
            va="bottom",
        )
        return data

    def _draw_pole(self, ax, results, norm) -> list:
        tmax = max(self.hi.value(), 1.0)
        handles, data = [], []
        for r in results:
            bins = self.bins.value()
            edges, counts, total = self._counts(
                r,
                ("pole", bins, tmax),
                lambda r=r, bins=bins: H.pole_counts(
                    r.maps.maps["theta"], r.maps.maps["phi"], bins, tmax
                ),
            )
            h = H.normalise(counts, (edges[1] - edges[0]) ** 2, total, norm)
            centres = 0.5 * (edges[:-1] + edges[1:])
            if h.max() > 0:
                levels = h.max() * np.array([0.1, 0.3, 0.5, 0.7, 0.9])
                ax.contour(
                    centres,
                    centres,
                    h.T,
                    levels=levels,
                    colors=[r.color],
                    linewidths=LINE_WIDTH * 0.75,
                    zorder=3,
                )
            mz, my, mx = r.maps.mean_direction
            mt = np.degrees(np.arctan2(np.hypot(mx, my), abs(mz)))
            mp = np.degrees(np.arctan2(my, mx))
            u, w = H.equal_area(np.array([mt]), np.array([mp]), tmax)
            ax.plot(u, w, "+", color=r.color, ms=12, mew=2.0, zorder=4)
            handles.append(Line2D([], [], color=r.color, lw=LINE_WIDTH, label=r.name))
            gu, gw = np.meshgrid(centres, centres, indexing="ij")
            data.append((r.name, ["u", "w", "value"], [gu.ravel(), gw.ravel(), h.ravel()]))
        handles.append(
            Line2D(
                [],
                [],
                ls="none",
                marker="+",
                ms=12,
                mew=2.0,
                color=fs.PALETTE["black"],
                label="Mean direction",
            )
        )
        step = 5.0 if tmax <= 30 else 15.0
        for t in np.arange(step, tmax + 1e-9, step):
            rr = np.sin(np.radians(t) / 2.0) / np.sin(np.radians(tmax) / 2.0)
            ax.add_patch(
                matplotlib.patches.Circle(
                    (0, 0), rr, fill=False, color=fs.PALETTE["grey_fill"], lw=0.8
                )
            )
            ax.text(
                rr * np.cos(np.radians(-45)),
                rr * np.sin(np.radians(-45)),
                f"{t:g}°",
                fontsize=12,
                color=fs.PALETTE["grey"],
            )
        ax.add_patch(matplotlib.patches.Circle((0, 0), 1.0, fill=False, color="black", lw=0.8))
        ax.axhline(0.0, color=fs.PALETTE["grey_fill"], lw=0.8, zorder=1)
        ax.axvline(0.0, color=fs.PALETTE["grey_fill"], lw=0.8, zorder=1)
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(1.08, -1.08)  # +y downwards, as in a z slice
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.text(1.1, 0.0, "$+x$", va="center")
        ax.text(0.0, 1.12, "$+y$", ha="center", va="top")
        ax.text(-1.08, -1.08, rf"$\theta \leq$ {tmax:g}°, equal area", va="top", fontsize=12)
        fs.simple_legend(ax, handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        return data

    # --- export -------------------------------------------------------------------------

    def save_figure(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save figure",
            str(Path.home() / "orientation.png"),
            "PNG (*.png);;EPS (*.eps);;PDF (*.pdf);;SVG (*.svg)",
        )
        if not path:
            return
        choice, ok = QInputDialog.getItem(self, "Save figure", "Size", list(EXPORT_SIZES), 0, False)
        if not ok:
            return
        width = EXPORT_SIZES[choice]
        with matplotlib.rc_context(fs.RC):
            fig = Figure(figsize=fs.SIZE, layout="constrained")
            self._render(fig)
            if width is not None:
                fs.to_print(fig, width)
            fs.save(fig, path)

    def save_csv(self) -> None:
        if not self._data:
            QMessageBox.information(self, "Save CSV", "Nothing is plotted.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save CSV", str(Path.home() / "orientation.csv"), "CSV (*.csv)"
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            header = None
            for name, columns, values in self._data:
                if header != columns:
                    header = columns
                    writer.writerow(["result", *columns])
                for row in zip(*values, strict=True):
                    writer.writerow([name, *(f"{v:.6g}" for v in row)])
