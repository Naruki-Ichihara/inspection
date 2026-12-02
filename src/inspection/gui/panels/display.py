"""Display panel: the display window and the positions of the three slices."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from inspection.gui.state import AXES, ViewerState

__all__ = ["DisplayPanel"]


class DisplayPanel(QWidget):
    """Controls bound to a :class:`ViewerState`; emits a signal after each change."""

    windowChanged = Signal()
    sliceChanged = Signal(int)  # axis
    visibilityChanged = Signal()
    autoWindowRequested = Signal()

    def __init__(self, state: ViewerState, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = state

        # display window
        self.low = QDoubleSpinBox()
        self.high = QDoubleSpinBox()
        for box in (self.low, self.high):
            box.setKeyboardTracking(False)
            box.valueChanged.connect(self._on_window)
        auto = QPushButton("Auto")
        auto.setToolTip("0.5 to 99.5 percentiles of the intensities")
        auto.clicked.connect(self.autoWindowRequested)
        window_box = QGroupBox("Display window")
        form = QFormLayout(window_box)
        form.addRow("Black", self.low)
        form.addRow("White", self.high)
        form.addRow("", auto)

        # slices
        slices_box = QGroupBox("Slices")
        grid = QGridLayout(slices_box)
        self.checks: list[QCheckBox] = []
        self.sliders: list[QSlider] = []
        self.spins: list[QSpinBox] = []
        for axis, name in enumerate(AXES):
            check = QCheckBox(name)
            check.setChecked(True)
            check.setToolTip(f"Show the slice normal to {name}")
            check.toggled.connect(self._on_visible)
            slider = QSlider(Qt.Orientation.Horizontal)
            spin = QSpinBox()
            spin.setKeyboardTracking(False)
            slider.valueChanged.connect(lambda v, a=axis: self._on_slice(a, v))
            spin.valueChanged.connect(lambda v, a=axis: self._on_slice(a, v))
            grid.addWidget(check, axis, 0)
            grid.addWidget(slider, axis, 1)
            grid.addWidget(spin, axis, 2)
            self.checks.append(check)
            self.sliders.append(slider)
            self.spins.append(spin)
        grid.setColumnStretch(1, 1)

        layout = QVBoxLayout(self)
        layout.addWidget(window_box)
        layout.addWidget(slices_box)
        layout.addStretch(1)
        self.sync()

    def sync(self) -> None:
        """Show the state's values without emitting signals."""
        has = self.state.volume is not None
        self.setEnabled(has)
        widgets = [self.low, self.high, *self.checks, *self.sliders, *self.spins]
        for w in widgets:
            w.blockSignals(True)
        try:
            if has:
                integer = np.issubdtype(self.state.volume.dtype, np.integer)
                decimals = 0 if integer else 4
                for box in (self.low, self.high):
                    box.setDecimals(decimals)
                    box.setRange(-1e12, 1e12)
                    box.setSingleStep(1.0 if integer else 0.01)
                self.low.setValue(self.state.window[0])
                self.high.setValue(self.state.window[1])
                for axis in range(3):
                    top = self.state.shape[axis] - 1
                    self.sliders[axis].setRange(0, top)
                    self.spins[axis].setRange(0, top)
                    self.sliders[axis].setValue(self.state.slices[axis])
                    self.spins[axis].setValue(self.state.slices[axis])
                    self.checks[axis].setChecked(self.state.visible[axis])
        finally:
            for w in widgets:
                w.blockSignals(False)

    # --- user input -------------------------------------------------------------------

    def _on_window(self) -> None:
        low, high = self.low.value(), self.high.value()
        if not high > low:  # keep the last valid window on screen
            return
        self.state.set_window(low, high)
        self.windowChanged.emit()

    def _on_slice(self, axis: int, value: int) -> None:
        index = self.state.set_slice(axis, value)
        for w in (self.sliders[axis], self.spins[axis]):
            w.blockSignals(True)
            w.setValue(index)
            w.blockSignals(False)
        self.sliceChanged.emit(axis)

    def _on_visible(self) -> None:
        self.state.visible = [c.isChecked() for c in self.checks]
        self.visibilityChanged.emit()
