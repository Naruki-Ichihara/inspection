"""Import images: choose the source, the slice range, the crop and the voxel size.

The dialog reads only what it needs to describe the source (the first image, and the
middle one for the preview). Pressing Import reads the volume in a worker thread through
:func:`inspection.io.read_sequence` or :func:`inspection.io.read_volume`, with a progress
bar; Cancel stops it between two slices.
"""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSettings, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from inspection import io
from inspection.gui.state import auto_window

__all__ = ["ImportDialog", "ImportSettings", "SourceInfo", "available_memory", "probe"]

_PREVIEW = 420  # preview size in pixels
_SETTINGS = ("inspection", "inspection")


def _qsettings() -> QSettings:
    """Where the last import settings are remembered (the user's registry on Windows)."""
    return QSettings(*_SETTINGS)


# --- what is read --------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceInfo:
    """A source as seen from its first image."""

    kind: str  # "sequence" or "volume"
    files: tuple[Path, ...]  # the slice files, or the one TIFF stack
    n_slices: int
    height: int
    width: int
    dtype: np.dtype


@dataclass(frozen=True)
class ImportSettings:
    """Everything needed to read a volume; ranges are half-open, as in ``range``."""

    source: SourceInfo
    z: tuple[int, int]
    y: tuple[int, int]
    x: tuple[int, int]
    spacing: tuple[float, float, float]  # mm, (z, y, x)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.z[1] - self.z[0], self.y[1] - self.y[0], self.x[1] - self.x[0])

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape)) * self.source.dtype.itemsize

    def read(self, progress=None) -> np.ndarray:
        crop = (slice(*self.y), slice(*self.x))
        full = self.y == (0, self.source.height) and self.x == (0, self.source.width)
        crop = None if full else crop
        if self.source.kind == "sequence":
            files = list(self.source.files[self.z[0] : self.z[1]])
            return io.read_sequence(files, crop=crop, progress=progress)
        return io.read_volume(self.source.files[0], slices=self.z, crop=crop, progress=progress)


def probe(kind: str, path: str | Path, pattern: str = "*.tif") -> SourceInfo:
    """Describe a source from its first image.

    Parameters
    ----------
    kind
        ``"sequence"``: ``path`` is a folder and ``pattern`` selects the slices in it.
        ``"volume"``: ``path`` is a multi-page TIFF.

    Raises
    ------
    ValueError
        If nothing is found or the first image cannot be read.
    """
    path = Path(path)
    if kind == "sequence":
        files = tuple(io.sequence_files(path / pattern))
        if not files:
            raise ValueError(f"no files match {pattern} in {path}")
        first = io.read_image(files[0])
        n = len(files)
    elif kind == "volume":
        import tifffile

        with tifffile.TiffFile(path) as tf:
            n = len(tf.pages)
        first = io.read_volume(path, slices=(0, 1))[0]
        files = (path,)
    else:
        raise ValueError(f"unknown source kind {kind!r}")
    return SourceInfo(kind, files, n, first.shape[0], first.shape[1], first.dtype)


def read_slice(source: SourceInfo, index: int) -> np.ndarray:
    if source.kind == "sequence":
        return io.read_image(source.files[index])
    return io.read_volume(source.files[0], slices=(index, index + 1))[0]


def available_memory() -> int | None:
    """Physical memory currently available, in bytes; ``None`` if unknown."""
    if sys.platform == "win32":

        class _Status(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _Status()
        status.dwLength = ctypes.sizeof(_Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullAvailPhys)
        return None
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None


def _gb(n: int) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{n / 1e6:.1f} MB"


# --- preview with a draggable crop rectangle -----------------------------------------------


class CropPreview(QWidget):
    """A slice scaled to fit, with the crop drawn on it; drag to draw a new crop."""

    cropDrawn = Signal(int, int, int, int)  # y0, y1, x0, x1 in image pixels

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(_PREVIEW, _PREVIEW)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._pixmap: QPixmap | None = None
        self._shape = (1, 1)  # image (height, width)
        self._crop = (0, 1, 0, 1)
        self._drag: QPointF | None = None
        self._drag_now: QPointF | None = None

    def set_image(self, image: np.ndarray | None) -> None:
        if image is None:
            self._pixmap = None
            self.update()
            return
        self._shape = image.shape
        # block means, not every n-th pixel: a strided preview of a CT slice is mostly noise
        step = max(1, int(np.ceil(max(image.shape) / _PREVIEW)))
        h, w = (n // step * step for n in image.shape)
        small = image[:h, :w].reshape(h // step, step, w // step, step).mean(axis=(1, 3))
        lo, hi = auto_window(small[None])
        grey = np.clip((small.astype(np.float32) - lo) / (hi - lo) * 255.0, 0, 255)
        grey = np.ascontiguousarray(grey.astype(np.uint8))
        h, w = grey.shape
        qimage = QImage(grey.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        self._pixmap = QPixmap.fromImage(qimage)
        self.update()

    def set_crop(self, y0: int, y1: int, x0: int, x1: int) -> None:
        self._crop = (y0, y1, x0, x1)
        self.update()

    def _frame(self) -> QRectF:
        """Where the image is drawn, in widget coordinates."""
        h, w = self._shape
        scale = min(self.width() / w, self.height() / h)
        dw, dh = w * scale, h * scale
        return QRectF((self.width() - dw) / 2, (self.height() - dh) / 2, dw, dh)

    def _to_image(self, p: QPointF) -> tuple[float, float]:
        f = self._frame()
        h, w = self._shape
        x = (p.x() - f.left()) / f.width() * w
        y = (p.y() - f.top()) / f.height() * h
        return float(np.clip(y, 0, h)), float(np.clip(x, 0, w))

    def _to_widget(self, y: float, x: float) -> QPointF:
        f = self._frame()
        h, w = self._shape
        return QPointF(f.left() + x / w * f.width(), f.top() + y / h * f.height())

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1f1f1f"))
        if self._pixmap is None:
            painter.setPen(QColor("#9a9a9a"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No source")
            return
        frame = self._frame()
        painter.drawPixmap(frame, self._pixmap, QRectF(self._pixmap.rect()))
        if self._drag is not None and self._drag_now is not None:
            rect = QRectF(self._drag, self._drag_now).normalized()
        else:
            y0, y1, x0, x1 = self._crop
            rect = QRectF(self._to_widget(y0, x0), self._to_widget(y1, x1))
        # dim outside the crop, outline the crop
        outside = QColor(0, 0, 0, 140)
        painter.fillRect(
            QRectF(frame.left(), frame.top(), frame.width(), rect.top() - frame.top()), outside
        )
        painter.fillRect(
            QRectF(frame.left(), rect.bottom(), frame.width(), frame.bottom() - rect.bottom()),
            outside,
        )
        painter.fillRect(
            QRectF(frame.left(), rect.top(), rect.left() - frame.left(), rect.height()), outside
        )
        painter.fillRect(
            QRectF(rect.right(), rect.top(), frame.right() - rect.right(), rect.height()), outside
        )
        painter.setPen(QPen(QColor("#ff7a45"), 1.5))
        painter.drawRect(rect)

    def mousePressEvent(self, event) -> None:
        if self._pixmap is not None and event.button() == Qt.MouseButton.LeftButton:
            self._drag = self._drag_now = event.position()

    def mouseMoveEvent(self, event) -> None:
        if self._drag is not None:
            self._drag_now = event.position()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is None:
            return
        (ya, xa), (yb, xb) = self._to_image(self._drag), self._to_image(event.position())
        self._drag = self._drag_now = None
        y0, y1 = sorted((int(round(ya)), int(round(yb))))
        x0, x1 = sorted((int(round(xa)), int(round(xb))))
        if y1 - y0 >= 1 and x1 - x0 >= 1:  # a click without a drag keeps the crop
            self.cropDrawn.emit(y0, y1, x0, x1)
        self.update()


# --- reading in a worker thread ------------------------------------------------------------


class _Cancelled(Exception):
    pass


class _Reader(QObject):
    progressed = Signal(int, int)
    done = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, settings: ImportSettings):
        super().__init__()
        self.settings = settings
        self.stop = False

    def _progress(self, done: int, total: int) -> None:
        if self.stop:
            raise _Cancelled
        self.progressed.emit(done, total)

    def run(self) -> None:
        try:
            volume = self.settings.read(progress=self._progress)
        except _Cancelled:
            self.cancelled.emit()
        except MemoryError:
            self.failed.emit(f"Not enough memory for {_gb(self.settings.nbytes)}.")
        except Exception as exc:  # report any reading error in the dialog
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.done.emit(volume)
        finally:
            # end the worker's event loop from inside it: a quit() queued to the main
            # thread would arrive only after the main thread has started waiting
            QThread.currentThread().quit()


# --- the dialog ---------------------------------------------------------------------------


class ImportDialog(QDialog):
    """Import settings; after ``exec()`` returns Accepted, ``volume`` and ``spacing`` hold
    the result.

    Parameters
    ----------
    before_read
        Called just before reading starts, e.g. to free the volume currently shown.
    """

    def __init__(self, parent: QWidget | None = None, before_read=None):
        super().__init__(parent)
        self.setWindowTitle("Import images")
        self.setModal(True)
        self.before_read = before_read
        self.source: SourceInfo | None = None
        self.volume: np.ndarray | None = None
        self.spacing: tuple[float, float, float] | None = None
        self._thread: QThread | None = None
        self._reader: _Reader | None = None

        # source
        self.kind_sequence = QRadioButton("Folder of slices")
        self.kind_volume = QRadioButton("Multi-page TIFF")
        self.kind_sequence.setChecked(True)
        kinds = QButtonGroup(self)
        kinds.addButton(self.kind_sequence)
        kinds.addButton(self.kind_volume)
        self.kind_sequence.toggled.connect(self._kind_changed)
        self.path = QLineEdit()
        self.path.setPlaceholderText("Folder or file")
        self.path.editingFinished.connect(self._probe)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        self.pattern = QLineEdit("*.tif")
        self.pattern.setToolTip("Glob pattern of the slice files; ordered by their numbers")
        self.pattern.editingFinished.connect(self._probe)
        self.found = QLabel()
        source_box = QGroupBox("Source")
        g = QGridLayout(source_box)
        row = QHBoxLayout()
        row.addWidget(self.kind_sequence)
        row.addWidget(self.kind_volume)
        row.addStretch(1)
        g.addLayout(row, 0, 0, 1, 3)
        g.addWidget(QLabel("Path"), 1, 0)
        g.addWidget(self.path, 1, 1)
        g.addWidget(browse, 1, 2)
        self.pattern_label = QLabel("Pattern")
        g.addWidget(self.pattern_label, 2, 0)
        g.addWidget(self.pattern, 2, 1)
        g.addWidget(self.found, 3, 0, 1, 3)

        # preview
        self.preview = CropPreview()
        self.preview.cropDrawn.connect(self._crop_drawn)
        self.preview_note = QLabel("Drag on the image to set the crop")
        self.preview_note.setStyleSheet("color: gray")

        # ranges: shown inclusive (first, last), stored half-open
        def spin():
            s = QSpinBox()
            s.setKeyboardTracking(False)
            s.valueChanged.connect(self._ranges_changed)
            return s

        self.z0, self.z1, self.y0, self.y1, self.x0, self.x1 = (spin() for _ in range(6))
        reset = QPushButton("Full")
        reset.setToolTip("Select all slices and the whole image")
        reset.clicked.connect(self._full_range)
        range_box = QGroupBox("Range (first to last, inclusive)")
        grid = QGridLayout(range_box)
        for r, (name, a, b) in enumerate(
            (
                ("Slices z", self.z0, self.z1),
                ("Rows y", self.y0, self.y1),
                ("Columns x", self.x0, self.x1),
            )
        ):
            grid.addWidget(QLabel(name), r, 0)
            grid.addWidget(a, r, 1)
            grid.addWidget(QLabel("to"), r, 2)
            grid.addWidget(b, r, 3)
        grid.addWidget(reset, 3, 3)

        # voxel size
        def size_box():
            s = QDoubleSpinBox()
            s.setDecimals(6)
            s.setRange(1e-6, 1e6)
            s.setValue(1.0)
            s.setSuffix(" mm")
            s.setKeyboardTracking(False)
            return s

        self.sz, self.sy, self.sx = size_box(), size_box(), size_box()
        self.isotropic = QCheckBox("Isotropic")
        self.isotropic.setChecked(True)
        self.isotropic.toggled.connect(self._isotropic_toggled)
        self.sx.valueChanged.connect(self._x_size_changed)
        voxel_box = QGroupBox("Voxel size")
        form = QFormLayout(voxel_box)
        form.addRow("", self.isotropic)
        form.addRow("x", self.sx)
        form.addRow("y", self.sy)
        form.addRow("z", self.sz)

        self.size_label = QLabel()
        self.size_label.setWordWrap(True)

        # bottom: progress and buttons
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.import_button = QPushButton("Import")
        self.import_button.setDefault(True)
        self.import_button.clicked.connect(self._start)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel)

        right = QVBoxLayout()
        right.addWidget(range_box)
        right.addWidget(voxel_box)
        right.addWidget(self.size_label)
        right.addStretch(1)
        left = QVBoxLayout()
        left.addWidget(self.preview)
        left.addWidget(self.preview_note)
        middle = QHBoxLayout()
        middle.addLayout(left)
        middle.addLayout(right, 1)
        buttons = QHBoxLayout()
        self.progress.setMinimumWidth(320)
        buttons.addWidget(self.progress)
        buttons.addStretch(1)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.import_button)
        layout = QVBoxLayout(self)
        layout.addWidget(source_box)
        layout.addLayout(middle)
        layout.addLayout(buttons)

        self._restore()
        self._isotropic_toggled(self.isotropic.isChecked())
        self._show_source()

    # --- source -------------------------------------------------------------------------

    def _kind(self) -> str:
        return "sequence" if self.kind_sequence.isChecked() else "volume"

    def _kind_changed(self) -> None:
        sequence = self._kind() == "sequence"
        self.pattern.setEnabled(sequence)
        self.pattern_label.setEnabled(sequence)
        self.source = None
        self._show_source()
        if self.path.text():
            self._probe()

    def _browse(self) -> None:
        start = self.path.text() or str(Path.home())
        if self._kind() == "sequence":
            chosen = QFileDialog.getExistingDirectory(self, "Folder of slices", start)
        else:
            chosen, _ = QFileDialog.getOpenFileName(
                self, "Multi-page TIFF", start, "TIFF (*.tif *.tiff);;All files (*)"
            )
        if chosen:
            self.path.setText(str(Path(chosen)))
            self._probe()

    def _probe(self) -> None:
        text = self.path.text().strip()
        if not text:
            return
        try:
            self.source = probe(self._kind(), text, self.pattern.text().strip() or "*")
        except Exception as exc:  # shown to the user; nothing is loaded
            self.source = None
            self._show_source(error=str(exc))
            return
        self._show_source()
        self._full_range()
        self._load_preview()

    def _show_source(self, error: str | None = None) -> None:
        s = self.source
        has = s is not None
        for w in (self.z0, self.z1, self.y0, self.y1, self.x0, self.x1, self.import_button):
            w.setEnabled(has)
        if error:
            self.found.setText(f"<span style='color:#c2410c'>{error}</span>")
        elif has:
            what = "files" if s.kind == "sequence" else "pages"
            self.found.setText(f"{s.n_slices} {what}, {s.width} × {s.height} (x × y), {s.dtype}")
        else:
            self.found.setText("")
        if not has:
            self.preview.set_image(None)
            self.size_label.setText("")

    def _load_preview(self) -> None:
        if self.source is None:
            return
        middle = (self.z0.value() + self.z1.value()) // 2
        try:
            self.preview.set_image(read_slice(self.source, middle))
        except Exception:  # the preview is optional
            self.preview.set_image(None)
        self.preview_note.setText(f"Slice {middle}. Drag on the image to set the crop")

    # --- ranges -------------------------------------------------------------------------

    def _full_range(self) -> None:
        s = self.source
        if s is None:
            return
        self._set_ranges((0, s.n_slices), (0, s.height), (0, s.width))

    def _set_ranges(self, z, y, x) -> None:
        s = self.source
        spins = (self.z0, self.z1, self.y0, self.y1, self.x0, self.x1)
        for w in spins:
            w.blockSignals(True)
        for (a, b), n, (lo, hi) in zip(
            ((self.z0, self.z1), (self.y0, self.y1), (self.x0, self.x1)),
            (s.n_slices, s.height, s.width),
            (z, y, x),
            strict=True,
        ):
            a.setRange(0, n - 1)
            b.setRange(0, n - 1)
            a.setValue(lo)
            b.setValue(hi - 1)
        for w in spins:
            w.blockSignals(False)
        self._ranges_changed()

    def _crop_drawn(self, y0: int, y1: int, x0: int, x1: int) -> None:
        self._set_ranges(self.settings().z, (y0, y1), (x0, x1))

    def _ranges_changed(self) -> None:
        if self.source is None:
            return
        # keep first <= last: the field just edited wins
        sender = self.sender()
        for a, b in ((self.z0, self.z1), (self.y0, self.y1), (self.x0, self.x1)):
            if a.value() > b.value():
                if sender is b:
                    a.setValue(b.value())
                else:
                    b.setValue(a.value())
        st = self.settings()
        self.preview.set_crop(st.y[0], st.y[1], st.x[0], st.x[1])
        nz, ny, nx = st.shape
        text = f"Volume {nx} × {ny} × {nz} (x × y × z), <b>{_gb(st.nbytes)}</b>"
        free = available_memory()
        if free is not None:
            text += f", available memory {_gb(free)}"
            if st.nbytes > 0.9 * free:
                text += "<br><span style='color:#c2410c'>Larger than the memory available.</span>"
        self.size_label.setText(text)

    # --- voxel size ---------------------------------------------------------------------

    def _isotropic_toggled(self, on: bool) -> None:
        self.sy.setEnabled(not on)
        self.sz.setEnabled(not on)
        if on:
            self._x_size_changed(self.sx.value())

    def _x_size_changed(self, value: float) -> None:
        if self.isotropic.isChecked():
            self.sy.setValue(value)
            self.sz.setValue(value)

    # --- settings -----------------------------------------------------------------------

    def settings(self) -> ImportSettings:
        if self.source is None:
            raise ValueError("no source")
        return ImportSettings(
            source=self.source,
            z=(self.z0.value(), self.z1.value() + 1),
            y=(self.y0.value(), self.y1.value() + 1),
            x=(self.x0.value(), self.x1.value() + 1),
            spacing=(self.sz.value(), self.sy.value(), self.sx.value()),
        )

    def _restore(self) -> None:
        q = _qsettings()
        if q.value("import/kind") == "volume":
            self.kind_volume.setChecked(True)
        self.pattern.setText(q.value("import/pattern", "*.tif"))
        self.isotropic.setChecked(q.value("import/isotropic", "true") in (True, "true"))
        for box, key in ((self.sx, "x"), (self.sy, "y"), (self.sz, "z")):
            box.setValue(float(q.value(f"import/voxel_{key}", 1.0)))
        last = q.value("import/path", "")
        if last and Path(last).exists():
            self.path.setText(last)

    def _remember(self) -> None:
        q = _qsettings()
        q.setValue("import/kind", self._kind())
        q.setValue("import/path", self.path.text())
        q.setValue("import/pattern", self.pattern.text())
        q.setValue("import/isotropic", self.isotropic.isChecked())
        for box, key in ((self.sx, "x"), (self.sy, "y"), (self.sz, "z")):
            q.setValue(f"import/voxel_{key}", box.value())

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.source is None and self.path.text():
            self._probe()

    # --- reading ------------------------------------------------------------------------

    def _start(self) -> None:
        settings = self.settings()
        free = available_memory()
        if free is not None and settings.nbytes > 0.9 * free:
            answer = QMessageBox.warning(
                self,
                "Import images",
                f"The volume needs {_gb(settings.nbytes)} but only {_gb(free)} is available."
                "\nImport anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._remember()
        if self.before_read is not None:
            self.before_read()
        self._set_busy(True)
        self.progress.setRange(0, settings.shape[0])
        self.progress.setValue(0)
        self._thread = QThread(self)
        self._reader = _Reader(settings)
        self._reader.moveToThread(self._thread)
        self._thread.started.connect(self._reader.run)
        self._reader.progressed.connect(self._progressed)
        self._reader.done.connect(self._done)
        self._reader.failed.connect(self._failed)
        self._reader.cancelled.connect(self._stopped)
        self._thread.start()

    def _set_busy(self, busy: bool) -> None:
        self.progress.setVisible(busy)
        self.import_button.setEnabled(not busy)
        for w in self.findChildren(QGroupBox):
            w.setEnabled(not busy)
        self.preview.setEnabled(not busy)
        self.cancel_button.setText("Stop" if busy else "Cancel")

    def _progressed(self, done: int, total: int) -> None:
        self.progress.setValue(done)
        self.progress.setFormat(f"%v / {total} slices")

    def _wait(self) -> None:
        if self._thread is not None:
            self._thread.wait()
            self._thread = None
            self._reader = None

    def _done(self, volume: np.ndarray) -> None:
        self._wait()
        self.volume = volume
        self.spacing = self.settings().spacing
        self.accept()

    def _failed(self, message: str) -> None:
        self._wait()
        self._set_busy(False)
        QMessageBox.critical(self, "Import images", message)

    def _stopped(self) -> None:
        self._wait()
        self._set_busy(False)

    def _cancel(self) -> None:
        if self._reader is not None:
            self._reader.stop = True  # the reader stops after the current slice
        else:
            self.reject()

    def reject(self) -> None:
        if self._reader is not None:  # Esc or the close button while reading: stop first
            self._reader.stop = True
            self._wait()
        super().reject()
