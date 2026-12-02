"""ROI panel: named regions of interest (box, cylinder, polygonal prism).

The list shows every region (tick to show it, double-click to rename); the editor below
shows the selected one as numbers. "Draw in 2D views" lets the left button draw the
selected region in the 2D views instead of moving the image (see the hint under it).
"""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from inspection.gui.roi_overlay import PALETTE
from inspection.gui.state import AXES, ViewerState
from inspection.roi import Box, Cylinder, Prism, Roi, in_plane_axes

__all__ = ["RoiPanel", "roi_color"]


def roi_color(index: int) -> str:
    """Default colour of the ``index``-th region added."""
    return PALETTE[index % len(PALETTE)]


def _swatch(color: str) -> QIcon:
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor(color))
    return QIcon(pixmap)


def _spin() -> QSpinBox:
    s = QSpinBox()
    s.setKeyboardTracking(False)
    return s


def _dspin() -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setDecimals(1)
    s.setRange(-1e7, 1e7)
    s.setKeyboardTracking(False)
    return s


def _kind(roi: Roi) -> str:
    return {Box: "Box", Cylinder: "Cylinder", Prism: "Polygon"}[type(roi)]


class RoiPanel(QWidget):
    """Regions of the :class:`ViewerState`; emits ``roisChanged`` after each edit."""

    roisChanged = Signal()
    drawToggled = Signal(bool)

    def __init__(self, state: ViewerState, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = state

        # list and buttons
        # column 0: colour (click to change); column 1: shown tick and name
        self.list = QTreeWidget()
        self.list.setColumnCount(2)
        self.list.setHeaderHidden(True)
        self.list.setRootIsDecorated(False)
        self.list.setEditTriggers(QTreeWidget.EditTrigger.NoEditTriggers)
        header = self.list.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.list.currentItemChanged.connect(
            lambda item, _prev: self._on_select(
                self.list.indexOfTopLevelItem(item) if item is not None else -1
            )
        )
        self.list.itemChanged.connect(self._on_item_changed)
        self.list.itemClicked.connect(self._on_item_clicked)
        self.list.itemDoubleClicked.connect(self._on_item_double_clicked)
        add_row = QHBoxLayout()
        for kind in ("Box", "Cylinder", "Polygon"):
            button = QPushButton(kind)
            button.setToolTip(f"Add a {kind.lower()} region")
            button.clicked.connect(lambda _=False, k=kind: self.add(k))
            add_row.addWidget(button)
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self.delete_selected)
        add_row.addWidget(self.delete_button)

        self.draw = QPushButton("Draw in 2D views")
        self.draw.setCheckable(True)
        self.draw.toggled.connect(self.drawToggled)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color: gray")

        # editors, one page per kind
        self.pages = QStackedWidget()
        self.pages.addWidget(QLabel("No region selected."))
        self.box_spins = [_spin() for _ in range(6)]
        box_page = QWidget()
        grid = QGridLayout(box_page)
        grid.setContentsMargins(0, 0, 0, 0)
        for r, name in enumerate(AXES):
            grid.addWidget(QLabel(name), r, 0)
            grid.addWidget(self.box_spins[2 * r], r, 1)
            grid.addWidget(QLabel("to"), r, 2)
            grid.addWidget(self.box_spins[2 * r + 1], r, 3)
        for s in self.box_spins:
            s.valueChanged.connect(self._box_edited)
        self.pages.addWidget(box_page)

        self.cyl_axis = QComboBox()
        self.cyl_axis.addItems(AXES)
        self.cyl_axis.currentIndexChanged.connect(self._cyl_axis_changed)
        self.cyl_first, self.cyl_last = _spin(), _spin()
        self.cyl_u, self.cyl_w, self.cyl_r = _dspin(), _dspin(), _dspin()
        self.cyl_r.setRange(0.0, 1e7)
        self.cyl_u_label, self.cyl_w_label = QLabel("centre y"), QLabel("centre x")
        cyl_page = QWidget()
        form = QFormLayout(cyl_page)
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("Axis", self.cyl_axis)
        form.addRow("First slice", self.cyl_first)
        form.addRow("Last slice", self.cyl_last)
        form.addRow(self.cyl_u_label, self.cyl_u)
        form.addRow(self.cyl_w_label, self.cyl_w)
        form.addRow("Radius", self.cyl_r)
        for s in (self.cyl_first, self.cyl_last, self.cyl_u, self.cyl_w, self.cyl_r):
            s.valueChanged.connect(self._cyl_edited)
        self.pages.addWidget(cyl_page)

        self.pri_axis = QComboBox()
        self.pri_axis.addItems(AXES)
        self.pri_axis.currentIndexChanged.connect(self._pri_axis_changed)
        self.pri_first, self.pri_last = _spin(), _spin()
        self.pri_count = QLabel()
        clear = QPushButton("Clear vertices")
        clear.clicked.connect(self._pri_clear)
        pri_page = QWidget()
        form = QFormLayout(pri_page)
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("Axis", self.pri_axis)
        form.addRow("First slice", self.pri_first)
        form.addRow("Last slice", self.pri_last)
        form.addRow("Vertices", self.pri_count)
        form.addRow("", clear)
        for s in (self.pri_first, self.pri_last):
            s.valueChanged.connect(self._pri_edited)
        self.pages.addWidget(pri_page)

        self.info = QLabel()
        self.info.setWordWrap(True)

        regions = QGroupBox("Regions")
        v = QVBoxLayout(regions)
        v.addWidget(self.list)
        v.addLayout(add_row)
        v.addWidget(self.draw)
        v.addWidget(self.hint)
        editor = QGroupBox("Selected region")
        v2 = QVBoxLayout(editor)
        v2.addWidget(self.pages)
        v2.addWidget(self.info)
        layout = QVBoxLayout(self)
        layout.addWidget(regions)
        layout.addWidget(editor)
        layout.addStretch(1)
        self.sync()

    # --- reading the state ------------------------------------------------------------

    @property
    def selected(self) -> int | None:
        return self.state.selected_roi

    def sync(self) -> None:
        """Rebuild the list and the editor from the state, without emitting."""
        s = self.state
        has = s.volume is not None
        self.setEnabled(has)
        self.list.blockSignals(True)
        self.list.clear()
        for i, roi in enumerate(s.rois):
            item = QTreeWidgetItem()
            item.setIcon(0, _swatch(s.roi_colors[i]))
            item.setToolTip(0, "Click to change the colour")
            item.setText(1, roi.name)
            item.setToolTip(1, f"{_kind(roi)}; double-click to rename")
            item.setFlags(
                item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEditable
            )
            item.setCheckState(
                1, Qt.CheckState.Checked if s.roi_visible[i] else Qt.CheckState.Unchecked
            )
            self.list.addTopLevelItem(item)
        if s.selected_roi is not None:
            self.list.setCurrentItem(self.list.topLevelItem(s.selected_roi))
        self.list.blockSignals(False)
        self.delete_button.setEnabled(s.selected_roi is not None)
        self.draw.setEnabled(s.selected_roi is not None)
        if s.selected_roi is None and self.draw.isChecked():
            self.draw.setChecked(False)
        self.show_selected()

    def show_selected(self) -> None:
        """Fill the editor with the selected region, without emitting."""
        s = self.state
        roi = None if s.selected_roi is None else s.rois[s.selected_roi]
        widgets = [
            *self.box_spins,
            self.cyl_axis,
            self.cyl_first,
            self.cyl_last,
            self.cyl_u,
            self.cyl_w,
            self.cyl_r,
            self.pri_axis,
            self.pri_first,
            self.pri_last,
        ]
        for w in widgets:
            w.blockSignals(True)
        try:
            if roi is None or s.volume is None:
                self.pages.setCurrentIndex(0)
                self.hint.setText("")
                self.info.setText("")
                return
            shape = s.shape
            if isinstance(roi, Box):
                self.pages.setCurrentIndex(1)
                for a, (lo, hi) in enumerate(roi.ranges):
                    for k, value in enumerate((lo, hi - 1)):
                        spin = self.box_spins[2 * a + k]
                        spin.setRange(0, shape[a] - 1)
                        spin.setValue(value)
                self.hint.setText("Drag a rectangle in any 2D view.")
            elif isinstance(roi, Cylinder):
                self.pages.setCurrentIndex(2)
                self.cyl_axis.setCurrentIndex(roi.axis)
                self._range_to(self.cyl_first, self.cyl_last, roi, shape)
                ua, wa = in_plane_axes(roi.axis)
                self.cyl_u_label.setText(f"Centre {AXES[ua]}")
                self.cyl_w_label.setText(f"Centre {AXES[wa]}")
                self.cyl_u.setValue(roi.center[0])
                self.cyl_w.setValue(roi.center[1])
                self.cyl_r.setValue(roi.radius)
                self.hint.setText(
                    f"In the {AXES[roi.axis]} view, drag from the centre outwards. "
                    "In the other views, drag to set the slice range."
                )
            else:
                self.pages.setCurrentIndex(3)
                self.pri_axis.setCurrentIndex(roi.axis)
                self._range_to(self.pri_first, self.pri_last, roi, shape)
                self.pri_count.setText(str(len(roi.vertices)))
                self.hint.setText(
                    f"In the {AXES[roi.axis]} view, click the vertices and double-click to "
                    "close. In the other views, drag to set the slice range."
                )
            b = roi.bounds(shape)
            size = " × ".join(str(b[a].stop - b[a].start) for a in (2, 1, 0))
            self.info.setText(f"{roi.voxel_count(shape):,} voxels; box {size} (x × y × z)")
        finally:
            for w in widgets:
                w.blockSignals(False)

    @staticmethod
    def _range_to(first: QSpinBox, last: QSpinBox, roi: Roi, shape) -> None:
        n = shape[roi.axis]
        for spin in (first, last):
            spin.setRange(0, n - 1)
        first.setValue(roi.range[0])
        last.setValue(roi.range[1] - 1)

    # --- editing ----------------------------------------------------------------------

    def set_roi(self, index: int, roi: Roi) -> None:
        """Replace region ``index`` and tell the views."""
        self.state.rois[index] = roi
        self.show_selected()
        self.roisChanged.emit()

    def add(self, kind: str) -> None:
        s = self.state
        if s.volume is None:
            return
        nz, ny, nx = s.shape
        n = len(s.rois) + 1
        if kind == "Box":
            roi = Box(
                f"Box {n}",
                z=(nz // 4, nz - nz // 4),
                y=(ny // 4, ny - ny // 4),
                x=(nx // 4, nx - nx // 4),
            )
        elif kind == "Cylinder":
            roi = Cylinder(
                f"Cylinder {n}",
                axis=0,
                range=(0, nz),
                center=(ny / 2, nx / 2),
                radius=min(ny, nx) / 4,
            )
        else:
            roi = Prism(f"Polygon {n}", axis=0, range=(0, nz))
        s.rois.append(roi)
        s.roi_visible.append(True)
        s.roi_colors.append(roi_color(len(s.rois) - 1))
        s.selected_roi = len(s.rois) - 1
        self.sync()
        self.roisChanged.emit()

    def delete_selected(self) -> None:
        s = self.state
        if s.selected_roi is None:
            return
        del s.rois[s.selected_roi]
        del s.roi_visible[s.selected_roi]
        del s.roi_colors[s.selected_roi]
        s.selected_roi = min(s.selected_roi, len(s.rois) - 1) if s.rois else None
        self.sync()
        self.roisChanged.emit()

    def _on_select(self, row: int) -> None:
        self.state.selected_roi = row if row >= 0 else None
        self.delete_button.setEnabled(row >= 0)
        self.draw.setEnabled(row >= 0)
        self.show_selected()
        self.roisChanged.emit()  # the selected region is drawn thicker

    def _on_item_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        if column != 0:
            return
        i = self.list.indexOfTopLevelItem(item)
        s = self.state
        colour = QColorDialog.getColor(QColor(s.roi_colors[i]), self, f"Colour of {s.rois[i].name}")
        if colour.isValid():
            s.roi_colors[i] = colour.name()
            self.sync()
            self.roisChanged.emit()

    def _on_item_double_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        if column == 1:
            self.list.editItem(item, 1)

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        i = self.list.indexOfTopLevelItem(item)
        s = self.state
        s.roi_visible[i] = item.checkState(1) == Qt.CheckState.Checked
        name = item.text(1).strip()
        if name and name != s.rois[i].name:
            s.rois[i] = replace(s.rois[i], name=name)
        self.roisChanged.emit()

    def _current(self) -> Roi | None:
        s = self.state
        return None if s.selected_roi is None else s.rois[s.selected_roi]

    def _box_edited(self) -> None:
        roi = self._current()
        if not isinstance(roi, Box):
            return
        v = [s.value() for s in self.box_spins]
        ranges = [(min(v[2 * a], v[2 * a + 1]), max(v[2 * a], v[2 * a + 1]) + 1) for a in range(3)]
        self.set_roi(self.state.selected_roi, replace(roi, z=ranges[0], y=ranges[1], x=ranges[2]))

    def _cyl_axis_changed(self, axis: int) -> None:
        roi = self._current()
        if not isinstance(roi, Cylinder) or axis == roi.axis:
            return
        shape = self.state.shape
        ua, wa = in_plane_axes(axis)
        self.set_roi(
            self.state.selected_roi,
            replace(
                roi,
                axis=axis,
                range=(0, shape[axis]),
                center=(shape[ua] / 2, shape[wa] / 2),
                radius=min(roi.radius, min(shape[ua], shape[wa]) / 2),
            ),
        )

    def _cyl_edited(self) -> None:
        roi = self._current()
        if not isinstance(roi, Cylinder):
            return
        a, b = self.cyl_first.value(), self.cyl_last.value()
        self.set_roi(
            self.state.selected_roi,
            replace(
                roi,
                range=(min(a, b), max(a, b) + 1),
                center=(self.cyl_u.value(), self.cyl_w.value()),
                radius=self.cyl_r.value(),
            ),
        )

    def _pri_axis_changed(self, axis: int) -> None:
        roi = self._current()
        if not isinstance(roi, Prism) or axis == roi.axis:
            return
        shape = self.state.shape
        self.set_roi(
            self.state.selected_roi, replace(roi, axis=axis, range=(0, shape[axis]), vertices=())
        )

    def _pri_edited(self) -> None:
        roi = self._current()
        if not isinstance(roi, Prism):
            return
        a, b = self.pri_first.value(), self.pri_last.value()
        self.set_roi(self.state.selected_roi, replace(roi, range=(min(a, b), max(a, b) + 1)))

    def _pri_clear(self) -> None:
        roi = self._current()
        if isinstance(roi, Prism):
            self.set_roi(self.state.selected_roi, replace(roi, vertices=()))
