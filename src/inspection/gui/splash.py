"""The start-up card: the logo, the name, the version and the copyright, shown while the
viewer loads.

Drawn here (no image file) in the logo's two colours: the grey of its ring and the orange
of its dot, on charcoal. It imports only Qt, so it can show before the viewer's heavy
modules (VTK, pyvista) are loaded.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QSplashScreen

from inspection import __version__

__all__ = ["COPYRIGHT", "splash_pixmap", "show_splash"]

COPYRIGHT = "© 2026 Naruki Ichihara"

GREY = "#7D838C"  # the logo's ring
ORANGE = "#FF5A1F"  # the logo's dot
_BACKGROUND = "#24272B"
_TEXT = "#E6E8EB"
_SIZE = (560, 300)  # logical pixels
_LOGO = Path(__file__).resolve().parent / "resources" / "icon.svg"


def _font(size: float, bold: bool = False) -> QFont:
    from inspection.gui.fonts import FAMILY

    font = QFont()
    font.setFamilies([FAMILY, "Liberation Sans", "Arimo", "Helvetica"])
    font.setPointSizeF(size)
    font.setBold(bold)
    return font


def splash_pixmap(ratio: float = 1.0) -> QPixmap:
    """The card, at ``ratio`` device pixels per logical pixel."""
    w, h = _SIZE
    pixmap = QPixmap(round(w * ratio), round(h * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(QColor(_BACKGROUND))
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)

    logo = 150.0
    top = (h - logo) / 2 - 12
    QSvgRenderer(str(_LOGO)).render(p, QRectF(44, top, logo, logo))

    x = 44 + logo + 40
    p.setPen(QColor(_TEXT))
    p.setFont(_font(30, bold=True))
    p.drawText(QRectF(x, top + 22, w - x - 30, 50), Qt.AlignmentFlag.AlignLeft, "inspection")
    p.setPen(QPen(QColor(ORANGE), 3))
    p.drawLine(round(x + 2), round(top + 82), round(x + 62), round(top + 82))
    p.setPen(QColor(ORANGE))
    p.setFont(_font(12, bold=True))
    p.drawText(QRectF(x, top + 94, w - x - 30, 24), Qt.AlignmentFlag.AlignLeft,
               f"version {__version__}")  # fmt: skip

    p.setPen(QPen(QColor(GREY), 1))
    p.drawLine(30, h - 44, w - 30, h - 44)
    p.setFont(_font(8.5))
    p.drawText(QRectF(30, h - 36, w - 60, 20), Qt.AlignmentFlag.AlignLeft,
               f"{COPYRIGHT}. MIT License.")  # fmt: skip
    p.end()
    return pixmap


def show_splash() -> QSplashScreen:
    """Show the card now (a QApplication must exist); ``finish(window)`` it when the
    viewer's window is up."""
    screen = QGuiApplication.primaryScreen()
    ratio = screen.devicePixelRatio() if screen is not None else 1.0
    splash = QSplashScreen(splash_pixmap(ratio), Qt.WindowType.WindowStaysOnTopHint)
    splash.show()
    QGuiApplication.processEvents()
    return splash
