"""Results panel: the analysis runs, like layers, with their display and statistics.

Each entry is one run (its parameters are kept with it); tick it to draw its map over the
slices. The selected entry shows which map is drawn, its colour map and range, the
opacity, the statistics of every map and the parameters of the run.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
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

from inspection.gui.results import COLORMAPS, LABELS, ResultLayer, default_range
from inspection.gui.state import ViewerState

__all__ = ["ResultsPanel"]

_STATS = ("mean", "std", "p5", "p50", "p95")


def _colorbar(cmap: str, width: int = 220, height: int = 12) -> QPixmap:
    import matplotlib

    rgba = matplotlib.colormaps[cmap](np.linspace(0.0, 1.0, width))[:, :3]
    row = (np.clip(rgba, 0, 1) * 255).astype(np.uint8)
    img = np.ascontiguousarray(np.repeat(row[None], height, axis=0))
    q = QImage(img.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(q)


class ResultsPanel(QWidget):
    """Lists ``state.results``; emits ``displayChanged`` when what is drawn changes."""

    displayChanged = Signal()

    def __init__(self, state: ViewerState, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = state

        self.list = QTreeWidget()
        self.list.setHeaderHidden(True)
        self.list.setRootIsDecorated(False)
        self.list.itemChanged.connect(self._on_item_changed)
        self.list.currentItemChanged.connect(lambda *_: self.show_selected())
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self.delete_selected)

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
        auto = QPushButton("Auto")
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
        self.stats_box = QGroupBox("Statistics")
        v = QVBoxLayout(self.stats_box)
        v.addWidget(self.table)
        v.addWidget(self.details)

        runs = QGroupBox("Runs")
        rv = QVBoxLayout(runs)
        rv.addWidget(self.list)
        rv.addWidget(self.delete_button)
        layout = QVBoxLayout(self)
        layout.addWidget(runs, 1)
        layout.addWidget(self.display_box)
        layout.addWidget(self.stats_box, 2)
        self.sync()

    # --- reading the state ------------------------------------------------------------

    def _current(self) -> ResultLayer | None:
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
        for layer in self.state.results:
            item = QTreeWidgetItem([layer.name])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(0, Qt.CheckState.Checked if layer.shown else Qt.CheckState.Unchecked)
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
        for w in (self.display_box, self.stats_box, self.delete_button):
            w.setEnabled(has)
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
        if layer is None or self.output.currentData() is None:
            return
        layer.output = self.output.currentData()
        self.show_selected()
        self.displayChanged.emit()

    def _look_changed(self) -> None:
        layer = self._current()
        if layer is None:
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
        if layer is None:
            return
        layer.ranges[layer.output] = default_range(layer.output, layer.stats[layer.output])
        self.show_selected()
        self.displayChanged.emit()

    def delete_selected(self) -> None:
        layer = self._current()
        if layer is None:
            return
        row = self.state.results.index(layer)
        del self.state.results[row]
        self.sync(select=row)
        self.displayChanged.emit()
