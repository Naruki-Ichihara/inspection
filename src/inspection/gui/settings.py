"""Application settings (Edit → Settings), remembered between sessions."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

__all__ = ["AppSettings", "SettingsDialog"]

_STORE = ("inspection", "inspection")


def _qsettings() -> QSettings:
    """Where settings are kept (the user's registry on Windows)."""
    return QSettings(*_STORE)


@dataclass
class AppSettings:
    """Settings of the viewer; each field is stored under ``settings/<name>``."""

    preview_voxels: int = 160
    """Axes preview: voxels along the longest axis of the reduced copy."""
    layout: str = "3d"
    """View layout, ``"3d"`` or ``"four"`` (set from the View menu)."""
    theme: str = "dark"
    """``"dark"``, ``"light"`` or ``"system"`` (set from View → Theme)."""

    @classmethod
    def load(cls) -> AppSettings:
        q = _qsettings()
        values = {}
        for f in fields(cls):
            raw = q.value(f"settings/{f.name}", f.default)
            try:
                values[f.name] = type(f.default)(raw)
            except (TypeError, ValueError):
                values[f.name] = f.default
        return cls(**values)

    def save(self) -> None:
        q = _qsettings()
        for f in fields(self):
            q.setValue(f"settings/{f.name}", getattr(self, f.name))


class SettingsDialog(QDialog):
    """Edit the settings; on OK they are saved and ``settings`` holds them."""

    def __init__(self, settings: AppSettings, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.settings = settings

        self.preview_voxels = QSpinBox()
        self.preview_voxels.setRange(32, 512)
        self.preview_voxels.setSingleStep(16)
        self.preview_voxels.setSuffix(" voxels")
        self.preview_voxels.setToolTip(
            "Resolution of the preview in Edit → Axes: voxels along the longest axis.\n"
            "Higher is sharper but slower to update."
        )

        form = QFormLayout()
        form.addRow(QLabel("<b>Axes preview</b>"))
        form.addRow("Resolution", self.preview_voxels)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.RestoreDefaults
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(
            lambda: self._show(AppSettings())
        )
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)
        self._show(settings)

    def _show(self, s: AppSettings) -> None:
        self.preview_voxels.setValue(s.preview_voxels)

    def accept(self) -> None:
        self.settings = replace(self.settings, preview_voxels=self.preview_voxels.value())
        self.settings.save()
        super().accept()
