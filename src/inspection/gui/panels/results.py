"""Results panel: the analysis runs, like layers, with their display and statistics.

Each entry is one run (its parameters are kept with it); tick it to draw its map over the
slices. The selected entry shows which map is drawn, its colour map and range, the
opacity, the statistics of every map and the parameters of the run. A segmentation
(:class:`~inspection.gui.results.LabelLayer`) is drawn in its class colours; its
statistics are the voxels of each class. Separate objects
(:class:`~inspection.gui.results.ObjectLayer`) are drawn in cycling colours; their
statistics are the number of objects and their sizes. An FE mesh
(:class:`~inspection.gui.results.MeshLayer`) is drawn cut by the slices, or in 3D as the
whole elements at the slices or its outer surface; fibre and matrix elements in two colours.

**Edit** (or a double click) opens the tool that made the selected result with the
settings of its run; running it again replaces the run's results
(:mod:`inspection.gui.runs`).
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from inspection.gui.plugins import tool_available
from inspection.gui.results import (
    COLORMAPS,
    LABELS,
    MESH_COLORS,
    MESH_DRAW,
    OBJECT_COLORS,
    LabelLayer,
    MeshLayer,
    ObjectLayer,
    ResultLayer,
    default_range,
)
from inspection.gui.runs import outdated, tool_of
from inspection.gui.state import ViewerState

__all__ = ["ResultsPanel"]

_STATS = ("mean", "std", "p5", "p50", "p95")
_CLASS_STATS = ("voxels", "fraction")
_OUTDATED = "#c62828"  # red: made from a result made again since


def _colorbar(cmap: str, width: int = 220, height: int = 12) -> QPixmap:
    import matplotlib

    rgba = matplotlib.colormaps[cmap](np.linspace(0.0, 1.0, width))[:, :3]
    row = (np.clip(rgba, 0, 1) * 255).astype(np.uint8)
    img = np.ascontiguousarray(np.repeat(row[None], height, axis=0))
    q = QImage(img.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(q)


def _class_bar(colors: list[str], width: int = 220, height: int = 12) -> QPixmap:
    """The class colours side by side."""
    rgb = [[int(c.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)] for c in colors]
    cols = np.array(rgb, np.uint8)[np.arange(width) * len(colors) // width]
    img = np.ascontiguousarray(np.repeat(cols[None], height, axis=0))
    q = QImage(img.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(q)


class ResultsPanel(QWidget):
    """Lists ``state.results``; emits ``displayChanged`` when what is drawn changes."""

    displayChanged = Signal()
    exportRequested = Signal()
    editRequested = Signal(object)

    def __init__(self, state: ViewerState, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = state

        self.list = QTreeWidget()
        self.list.setHeaderHidden(True)
        self.list.setRootIsDecorated(False)
        self.list.itemChanged.connect(self._on_item_changed)
        self.list.currentItemChanged.connect(lambda *_: self.show_selected())
        self.list.itemDoubleClicked.connect(lambda *_: self._edit())
        self.edit_button = QPushButton("Edit...")
        self.edit_button.setToolTip(
            "Open the tool that made the selected result with its settings; running it "
            "again replaces the result"
        )
        self.edit_button.clicked.connect(self._edit)
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self.delete_selected)
        self.export_button = QPushButton("Export...")
        self.export_button.setToolTip("Save the selected result to a file (.npz)")
        self.export_button.clicked.connect(self.exportRequested)

        # display of the selected result
        self.output = QComboBox()
        self.output.currentIndexChanged.connect(self._output_changed)
        self.cmap = QComboBox()
        self.cmap.addItems(COLORMAPS)
        self.cmap.currentTextChanged.connect(self._look_changed)
        self.lo, self.hi = QDoubleSpinBox(), QDoubleSpinBox()
        for s in (self.lo, self.hi):
            s.setRange(-1e6, 1e6)
            s.setDecimals(2)
            s.setKeyboardTracking(False)
            s.valueChanged.connect(self._look_changed)
        auto = self._auto = QPushButton("Auto")
        auto.clicked.connect(self._auto_range)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.valueChanged.connect(self._look_changed)
        self.bar = QLabel()
        rng = QHBoxLayout()
        rng.addWidget(self.lo)
        rng.addWidget(QLabel("to"))
        rng.addWidget(self.hi)
        rng.addWidget(auto)
        self.display_box = QGroupBox("Display")
        form = QFormLayout(self.display_box)
        form.addRow("Map", self.output)
        form.addRow("Colours", self.cmap)
        form.addRow("", self.bar)
        form.addRow("Range", rng)
        form.addRow("Opacity", self.opacity)

        self.table = QTableWidget(0, len(_STATS))
        self.table.setHorizontalHeaderLabels(_STATS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.outdated: dict[int, str] = {}
        self.stale_info = QLabel()
        self.stale_info.setWordWrap(True)
        self.stale_info.setStyleSheet(f"color: {_OUTDATED}")
        self.stale_info.setVisible(False)
        self.stats_box = QGroupBox("Statistics")
        v = QVBoxLayout(self.stats_box)
        v.addWidget(self.table)
        v.addWidget(self.details)

        runs = QGroupBox("Runs")
        rv = QVBoxLayout(runs)
        rv.addWidget(self.list)
        rv.addWidget(self.stale_info)
        buttons = QHBoxLayout()
        buttons.addWidget(self.edit_button)
        buttons.addWidget(self.export_button)
        buttons.addWidget(self.delete_button)
        rv.addLayout(buttons)
        layout = QVBoxLayout(self)
        layout.addWidget(runs, 1)
        layout.addWidget(self.display_box)
        layout.addWidget(self.stats_box, 2)
        self.sync()

    # --- reading the state ------------------------------------------------------------

    def current(self) -> ResultLayer | LabelLayer | ObjectLayer | None:
        """The selected result."""
        return self._current()

    def _current(self) -> ResultLayer | LabelLayer | ObjectLayer | None:
        i = (
            self.list.indexOfTopLevelItem(self.list.currentItem())
            if self.list.currentItem()
            else -1
        )
        return self.state.results[i] if 0 <= i < len(self.state.results) else None

    def sync(self, select: int | None = None) -> None:
        """Rebuild the list from the state (``select``: row to select)."""
        current = (
            self.list.indexOfTopLevelItem(self.list.currentItem())
            if self.list.currentItem()
            else -1
        )
        self.list.blockSignals(True)
        self.list.clear()
        self.outdated = outdated(self.state.results)
        for i, layer in enumerate(self.state.results):
            why = self.outdated.get(i)
            item = QTreeWidgetItem([f"! {layer.name}" if why else layer.name])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(0, Qt.CheckState.Checked if layer.shown else Qt.CheckState.Unchecked)
            if why:
                item.setForeground(0, QBrush(QColor(_OUTDATED)))
                item.setToolTip(0, f"{layer.name}: out of date. {why} Edit and run it again.")
            else:
                item.setToolTip(0, layer.name)
            self.list.addTopLevelItem(item)
        row = select if select is not None else current
        if self.state.results:
            row = min(max(row, 0), len(self.state.results) - 1)
            self.list.setCurrentItem(self.list.topLevelItem(row))
        self.list.blockSignals(False)
        self.show_selected()

    def show_selected(self) -> None:
        layer = self._current()
        has = layer is not None
        for w in (self.display_box, self.stats_box, self.delete_button, self.export_button):
            w.setEnabled(has)
        self.edit_button.setEnabled(has and tool_available(tool_of(layer)))
        self._show_outdated()
        widgets = (self.output, self.cmap, self.lo, self.hi, self.opacity)
        for w in widgets:
            w.blockSignals(True)
        try:
            self.output.clear()
            self.table.setRowCount(0)
            if not has:
                self.details.setText("")
                self.bar.clear()
                return
            labels = isinstance(layer, (LabelLayer, ObjectLayer, MeshLayer))
            for w in (self.cmap, self.lo, self.hi, self._auto):
                w.setEnabled(not labels)
            if isinstance(layer, LabelLayer):
                self._show_labels(layer)
                return
            if isinstance(layer, ObjectLayer):
                self._show_objects(layer)
                return
            if isinstance(layer, MeshLayer):
                self._show_mesh(layer)
                return
            self.table.setColumnCount(len(_STATS))
            self.table.setHorizontalHeaderLabels(_STATS)
            for name in layer.maps.maps:
                self.output.addItem(LABELS[name], name)
            self.output.setCurrentIndex(list(layer.maps.maps).index(layer.output))
            self.cmap.setCurrentText(layer.colormap)
            lo, hi = layer.range
            self.lo.setValue(lo)
            self.hi.setValue(hi)
            self.opacity.setValue(round(layer.opacity * 100))
            self.bar.setPixmap(_colorbar(layer.colormap))
            self.table.setRowCount(len(layer.stats))
            labels = []
            for r, (name, st) in enumerate(layer.stats.items()):
                labels.append(name)
                for c, key in enumerate(_STATS):
                    value = st.get(key, np.nan)
                    self.table.setItem(r, c, QTableWidgetItem(f"{value:.3g}"))
            self.table.setVerticalHeaderLabels(labels)
            self.details.setText(self._describe(layer))
        finally:
            for w in widgets:
                w.blockSignals(False)

    def _show_outdated(self) -> None:
        """Under the list: why the selected result is out of date, if it is."""
        item = self.list.currentItem()
        why = self.outdated.get(self.list.indexOfTopLevelItem(item)) if item else None
        self.stale_info.setText(f"Out of date: {why} Edit and run it again." if why else "")
        self.stale_info.setVisible(bool(why))

    def _show_labels(self, layer: LabelLayer) -> None:
        self.output.addItem("Classes", "labels")
        self.opacity.setValue(round(layer.opacity * 100))
        self.bar.setPixmap(_class_bar(layer.colors))
        self.table.setColumnCount(len(_CLASS_STATS))
        self.table.setHorizontalHeaderLabels(_CLASS_STATS)
        self.table.setRowCount(len(layer.stats))
        for r, st in enumerate(layer.stats.values()):
            self.table.setItem(r, 0, QTableWidgetItem(f"{st['count']:,}"))
            self.table.setItem(r, 1, QTableWidgetItem(f"{st['fraction']:.4f}"))
        self.table.setVerticalHeaderLabels(list(layer.stats))
        p = layer.params
        total = sum(st["count"] for st in layer.stats.values())
        text = f"Region: {layer.region}, {total:,} voxels labelled<br>"
        if "annotated" in p:  # InSegt
            text += (
                f"InSegt, annotated slices {', '.join(str(i) for i in p['annotated'])} "
                f"along {p['axis']}<br>"
                f"σ = {', '.join(f'{v:g}' for v in p['sigmas'])}, tree {p['branching']}"
                f"<sup>{p['layers']}</sup>, patch {p['patch_size']}"
            )
        elif p.get("reconstructed"):
            text += f"Reconstructed from {p['source']}: cylinders of {p['diameter']:g} px" + (
                f", {p['gap']:g} px apart at least" if p.get("gap") else ""
            )
        self.details.setText(text)

    def _show_objects(self, layer: ObjectLayer) -> None:
        self.output.addItem("Objects", "voxels")
        if layer.lines is not None:
            self.output.addItem("Centre lines (3D)", "lines")
            self.output.setCurrentIndex(self.output.findData(layer.draw))
        self.opacity.setValue(round(layer.opacity * 100))
        self.bar.setPixmap(_class_bar(OBJECT_COLORS[:12]))
        self.table.setColumnCount(len(_STATS))
        self.table.setHorizontalHeaderLabels(_STATS)
        self.table.setRowCount(len(layer.stats))
        for r, st in enumerate(layer.stats.values()):
            for c, key in enumerate(_STATS):
                self.table.setItem(r, c, QTableWidgetItem(f"{st.get(key, np.nan):.4g}"))
        self.table.setVerticalHeaderLabels(list(layer.stats))
        self.details.setText(f"Region: {layer.region}, {layer.count:,} objects<br>{layer.summary}")

    def _show_mesh(self, layer: MeshLayer) -> None:
        for key, text in MESH_DRAW.items():
            self.output.addItem(text, key)
        self.output.setCurrentIndex(max(0, self.output.findData(layer.draw)))
        self.opacity.setValue(round(layer.opacity * 100))
        self.bar.setPixmap(_class_bar([MESH_COLORS["fibre"], MESH_COLORS["matrix"]]))
        m = layer.mesh
        fibre = int((m.material == 1).sum())
        self.table.setColumnCount(1)
        self.table.setHorizontalHeaderLabels(["elements"])
        self.table.setRowCount(2)
        self.table.setItem(0, 0, QTableWidgetItem(f"{fibre:,}"))
        self.table.setItem(1, 0, QTableWidgetItem(f"{m.n_elements - fibre:,}"))
        self.table.setVerticalHeaderLabels(["fibre (orange)", "matrix (blue)"])
        self.details.setText(
            f"Region: {layer.region}, {m.n_nodes:,} nodes, {m.n_elements:,} elements "
            f"({m.ele_type})<br>{layer.summary}"
        )

    @staticmethod
    def _describe(layer: ResultLayer) -> str:
        p = layer.params
        mz, my, mx = layer.maps.mean_direction
        count = next(iter(layer.stats.values()))["count"]
        ref = p["reference"]
        ref_text = "mean direction" if ref == "mean" else f"({', '.join(f'{v:g}' for v in ref)})"
        return (
            f"Region: {layer.region}, {count:,} voxels<br>"
            f"Mean direction (z, y, x): ({mz:.4f}, {my:.4f}, {mx:.4f})<br>"
            f"σ = {p['sigma']:g} voxels, boundary {p['mode']}"
            + (f", angle reference {ref_text}" if "angle" in layer.maps.maps else "")
        )

    # --- editing ----------------------------------------------------------------------

    def _on_item_changed(self, item: QTreeWidgetItem, _column: int) -> None:
        i = self.list.indexOfTopLevelItem(item)
        self.state.results[i].shown = item.checkState(0) == Qt.CheckState.Checked
        self.displayChanged.emit()

    def _output_changed(self) -> None:
        layer = self._current()
        if layer is None or isinstance(layer, LabelLayer) or self.output.currentData() is None:
            return
        if isinstance(layer, (ObjectLayer, MeshLayer)):
            layer.draw = self.output.currentData()
            self.displayChanged.emit()
            return
        layer.output = self.output.currentData()
        self.show_selected()
        self.displayChanged.emit()

    def _look_changed(self) -> None:
        layer = self._current()
        if layer is None:
            return
        if isinstance(layer, (LabelLayer, ObjectLayer, MeshLayer)):
            layer.opacity = self.opacity.value() / 100.0
            self.displayChanged.emit()
            return
        lo, hi = self.lo.value(), self.hi.value()
        if hi > lo:
            layer.ranges[layer.output] = (lo, hi)
        layer.colormaps[layer.output] = self.cmap.currentText()
        layer.opacity = self.opacity.value() / 100.0
        self.bar.setPixmap(_colorbar(layer.colormap))
        self.displayChanged.emit()

    def _auto_range(self) -> None:
        layer = self._current()
        if layer is None or isinstance(layer, (LabelLayer, ObjectLayer, MeshLayer)):
            return
        layer.ranges[layer.output] = default_range(layer.output, layer.stats[layer.output])
        self.show_selected()
        self.displayChanged.emit()

    def _edit(self) -> None:
        layer = self._current()
        if layer is not None and tool_available(tool_of(layer)):
            self.editRequested.emit(layer)

    def delete_selected(self) -> None:
        layer = self._current()
        if layer is None:
            return
        row = next(i for i, r in enumerate(self.state.results) if r is layer)
        del self.state.results[row]
        self.sync(select=row)
        self.displayChanged.emit()
