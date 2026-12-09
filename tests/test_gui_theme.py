"""View → Theme: light, dark or the system's, kept for the next start."""

import pytest

pytest.importorskip("pyvistaqt")
pytest.importorskip("pytestqt")

from PySide6.QtWidgets import QApplication  # noqa: E402

from inspection.gui.main_window import MainWindow  # noqa: E402
from inspection.gui.settings import AppSettings  # noqa: E402


def lightness() -> int:
    return QApplication.instance().palette().window().color().lightness()


def test_the_theme_switches_and_is_kept(qtbot):
    w = MainWindow(off_screen=True)
    qtbot.addWidget(w)
    try:
        assert w.theme_actions["dark"].isChecked()  # the default
        w.theme_actions["system"].trigger()
        assert AppSettings.load().theme == "system"
        w.theme_actions["dark"].trigger()
        qtbot.waitUntil(lambda: lightness() < 80)
        assert AppSettings.load().theme == "dark"
        w.theme_actions["light"].trigger()
        qtbot.waitUntil(lambda: lightness() > 180)
        assert AppSettings.load().theme == "light"
        again = MainWindow(off_screen=True)  # the next start: the menu shows it
        qtbot.addWidget(again)
        assert again.theme_actions["light"].isChecked()
        again.close()
    finally:
        w.set_theme("system")
        w.close()
