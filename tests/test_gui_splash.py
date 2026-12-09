"""The start-up card: drawn at any pixel ratio, shown and finished with the window."""

import pytest

pytest.importorskip("pytestqt")

from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import QWidget  # noqa: E402

from inspection.gui.splash import ORANGE, show_splash, splash_pixmap  # noqa: E402


def test_the_card_is_drawn_in_the_logo_colours(qtbot):
    for ratio in (1.0, 2.0):
        pixmap = splash_pixmap(ratio)
        assert pixmap.width() == round(560 * ratio) and pixmap.devicePixelRatio() == ratio
        image = pixmap.toImage()
        colours = {image.pixelColor(x, y).name() for x in range(0, image.width(), 3)
                   for y in range(0, image.height(), 3)}  # fmt: skip
        assert QColor(ORANGE).name() in colours  # the logo's dot, the version


def test_the_card_closes_with_the_window(qtbot):
    splash = show_splash()
    assert splash.isVisible()
    window = QWidget()
    qtbot.addWidget(window)
    window.show()
    splash.finish(window)
    qtbot.waitUntil(lambda: not splash.isVisible(), timeout=5000)
