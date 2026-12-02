"""Keep the tests away from the user's settings and material folder."""

import importlib.util

import pytest


@pytest.fixture(autouse=True)
def private_home(tmp_path, monkeypatch):
    """User materials go to a temporary folder."""
    monkeypatch.setenv("INSPECTION_HOME", str(tmp_path / "home"))


@pytest.fixture(autouse=True)
def private_qsettings(tmp_path, monkeypatch):
    """GUI settings go to an ini file in a temporary folder, not the registry."""
    if any(importlib.util.find_spec(m) is None for m in ("PySide6", "pyvistaqt")):
        return
    from PySide6.QtCore import QSettings

    ini = str(tmp_path / "settings.ini")

    def store():
        return QSettings(ini, QSettings.Format.IniFormat)

    for name in ("settings", "import_dialog", "orientation_dialog"):
        module = importlib.import_module(f"inspection.gui.{name}")
        monkeypatch.setattr(module, "_qsettings", store)
