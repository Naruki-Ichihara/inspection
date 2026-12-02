"""Edit → Axes: swap and flip the axes of the volume, with a low-resolution 3D preview.

The preview is a reduced copy of the volume shown (every n-th voxel, about 160 voxels
along the longest axis), transformed in memory at once. Nothing is applied to the full
volume until the dialog is accepted; the main window then reads the source images again,
one by one, straight into the new layout.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from inspection.gui.state import ViewerState
from inspection.gui.view3d import Viewer3D
from inspection.volume import AxisTransform

__all__ = ["AxesDialog", "reduced"]

_PREVIEW_VOXELS = 160


def reduced(volume: np.ndarray, spacing, target: int = _PREVIEW_VOXELS):
    """Every n-th voxel of ``volume`` so the longest axis has about ``target`` voxels.

    Returns the reduced copy and its voxel size.
    """
    step = max(1, int(np.ceil(max(volume.shape) / target)))
    small = np.ascontiguousarray(volume[::step, ::step, ::step])
    return small, tuple(s * step for s in spacing)


class AxesDialog(QDialog):
    """Choose swaps and flips; ``transform`` holds them, relative to the volume shown."""

    def __init__(
        self,
        volume: np.ndarray,
        spacing: tuple[float, float, float],
        window: tuple[float, float],
        note: str = "",
        parent: QWidget | None = None,
        off_screen=None,
        preview_voxels: int = _PREVIEW_VOXELS,
    ):
        super().__init__(parent)
        self.setWindowTitle("Axes")
        self.setModal(True)
        self.transform = AxisTransform()
        self._shape = volume.shape
        self._spacing = tuple(spacing)
        self._small, self._small_spacing = reduced(volume, spacing, preview_voxels)
        self._step = round(self._small_spacing[0] / self._spacing[0])
        self._window = window

        self.preview_state = ViewerState()
        # created with its parent: a parentless VTK widget becomes a window of its own
        self.preview = Viewer3D(self.preview_state, parent=self, off_screen=off_screen)
        self.preview.setMinimumSize(420, 380)

        swap_box = QGroupBox("Swap")
        g = QGridLayout(swap_box)
        for col, (a, b) in enumerate(((1, 2), (0, 1), (0, 2))):
            button = QPushButton(f"{'zyx'[a]} ↔ {'zyx'[b]}")
            button.clicked.connect(lambda _=False, a=a, b=b: self._add(AxisTransform.swap(a, b)))
            g.addWidget(button, 0, col)
        flip_box = QGroupBox("Flip")
        g = QGridLayout(flip_box)
        for col in range(3):
            button = QPushButton(f"{'zyx'[col]}")
            button.setToolTip(f"Reverse the {'zyx'[col]} axis")
            button.clicked.connect(lambda _=False, a=col: self._add(AxisTransform.flipped(a)))
            g.addWidget(button, 0, col)

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        reset = QPushButton("Reset")
        reset.clicked.connect(self._reset)
        note_label = QLabel(note)
        note_label.setWordWrap(True)
        note_label.setStyleSheet("color: gray")

        self.apply_button = QPushButton("Apply")
        self.apply_button.setDefault(True)
        self.apply_button.clicked.connect(self.accept)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)

        controls = QVBoxLayout()
        controls.addWidget(swap_box)
        controls.addWidget(flip_box)
        controls.addWidget(self.summary)
        controls.addWidget(reset)
        controls.addStretch(1)
        controls.addWidget(note_label)
        top = QHBoxLayout()
        top.addWidget(self.preview, 1)
        top.addLayout(controls)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(self.apply_button)
        layout = QVBoxLayout(self)
        layout.addLayout(top, 1)
        layout.addLayout(buttons)
        self.resize(820, 480)
        self._refresh()

    def _add(self, step: AxisTransform) -> None:
        self.transform = self.transform.then(step)
        self._refresh()

    def _reset(self) -> None:
        self.transform = AxisTransform()
        self._refresh()

    def _refresh(self) -> None:
        t = self.transform
        small = np.ascontiguousarray(t.apply(self._small))
        self.preview_state.set_volume(small, t.spacing(self._small_spacing))
        self.preview_state.window = self._window
        self.preview.reload()
        nz, ny, nx = t.shape(self._shape)
        sz, sy, sx = t.spacing(self._spacing)
        if t.is_identity:
            text = "No change."
        else:
            text = (
                f"<b>{t.describe()}</b><br>"
                f"{nx} × {ny} × {nz} (x × y × z)<br>voxel {sx:g} × {sy:g} × {sz:g} mm"
            )
        text += f"<br><span style='color:gray'>Preview: 1 in {self._step} voxels per axis</span>"
        self.summary.setText(text)
        self.apply_button.setEnabled(not t.is_identity)

    def done(self, result: int) -> None:
        self.preview.close()
        super().done(result)
