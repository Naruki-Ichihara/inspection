"""Export → Slices as TIFF: slices of the volume as images, with the overlays shown.

A slice is rendered at one pixel per voxel: the grey values through the display window,
and over them every result ticked in the Results panel, in list order, as it is drawn in
the 2D views (:func:`render_slice`):

* orientation maps in their colour map and range (outside the region transparent);
* InSegt classes in their class colours;
* objects (Otsu, tracked fibres drawn as voxels) in their cycling colours;

each with the layer's opacity. Centre lines (3D only) are not drawn. Slices are taken
normal to z, y or x, optionally cropped to the bounding box of a region, and written one
TIFF per slice or all in one multi-page TIFF (8 bits per channel, uncompressed): RGB if
an overlay is drawn, else one grey channel (a third of the size).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from inspection.gui.region_window import objects_overlay
from inspection.gui.results import LabelLayer, MeshLayer, ObjectLayer, ResultLayer
from inspection.gui.state import AXES, ViewerState
from inspection.roi import in_plane_axes

__all__ = ["ExportDialog", "draws_overlays", "export_slices", "render_slice"]

_PLANES = ("y–x", "z–x", "z–y")


def _grey(values: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    lo, hi = window
    g = (values.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(g, 0, 255).astype(np.uint8)


def _layer_rgba(layer, values: np.ndarray) -> np.ndarray | None:
    """``(h, w, 4)`` float RGBA in [0, 1] of a layer's values on a slice; None: not drawn."""
    if isinstance(layer, ResultLayer):
        import matplotlib

        lo, hi = layer.range
        rgba = matplotlib.colormaps[layer.colormap]((values - lo) / (hi - lo))
        rgba[..., 3] = np.where(np.isfinite(values), 1.0, 0.0)
        return rgba
    if isinstance(layer, LabelLayer):
        colors = np.zeros((len(layer.classes) + 1, 4))
        for k, c in enumerate(layer.colors, start=1):
            q = c.lstrip("#")
            colors[k] = [int(q[i : i + 2], 16) / 255.0 for i in (0, 2, 4)] + [1.0]
        return colors[np.minimum(values, len(layer.classes))]
    if isinstance(layer, ObjectLayer):
        if layer.draw == "lines":
            return None  # centre lines are drawn in 3D only
        return objects_overlay(values, 255).astype(np.float64) / 255.0
    return None


def _layer_values(layer) -> tuple[np.ndarray, tuple[slice, slice, slice]]:
    if isinstance(layer, ResultLayer):
        return layer.maps.maps[layer.output], layer.maps.bounds
    return layer.labels, layer.bounds


def draws_overlays(state: ViewerState) -> bool:
    """Whether a result is drawn over the slices (shown, and not as 3D centre lines or an
    FE mesh, which exports leave out)."""
    return any(
        r.shown
        and not isinstance(r, MeshLayer)
        and not (isinstance(r, ObjectLayer) and r.draw == "lines")
        for r in state.results
    )


def render_slice(
    state: ViewerState,
    axis: int,
    index: int,
    crop: tuple[slice, slice, slice] | None = None,
    overlays: bool = True,
    colour: bool = True,
) -> np.ndarray:
    """One slice as an ``(H, W, 3)`` uint8 RGB image, one pixel per voxel; with
    ``colour=False``, the ``(H, W)`` grey image (no overlays).

    Parameters
    ----------
    state
        The viewer: volume, display window and results.
    axis
        The slice is normal to this array axis (0 = z, 1 = y, 2 = x); its rows and
        columns are the two other axes in array order.
    index
        Index of the slice along ``axis``.
    crop
        ``(z, y, x)`` slices limiting the in-plane extent (e.g. a region's bounds); the
        entry for ``axis`` is ignored. Default: the whole plane.
    overlays
        Draw the results that are shown.
    colour
        RGB; False: one grey channel, without overlays.
    """
    shape = state.shape
    ua, wa = in_plane_axes(axis)
    if crop is None:
        crop = tuple(slice(0, n) for n in shape)
    cu, cw = crop[ua], crop[wa]
    take = [slice(None)] * 3
    take[axis] = index
    take[ua], take[wa] = cu, cw
    grey = _grey(state.volume[tuple(take)], state.window)
    if not colour:
        return grey
    rgb = np.repeat(grey[..., None], 3, axis=2).astype(np.float64) / 255.0
    if not overlays:
        return (rgb * 255.0 + 0.5).astype(np.uint8)
    for layer in state.results:
        if not layer.shown or isinstance(layer, MeshLayer):
            continue
        values, b = _layer_values(layer)
        if not b[axis].start <= index < b[axis].stop:
            continue
        # the layer's extent within the crop, in the plane
        u0, u1 = max(b[ua].start, cu.start), min(b[ua].stop, cu.stop)
        w0, w1 = max(b[wa].start, cw.start), min(b[wa].stop, cw.stop)
        if u0 >= u1 or w0 >= w1:
            continue
        local = [slice(None)] * 3
        local[axis] = index - b[axis].start
        local[ua] = slice(u0 - b[ua].start, u1 - b[ua].start)
        local[wa] = slice(w0 - b[wa].start, w1 - b[wa].start)
        rgba = _layer_rgba(layer, values[tuple(local)])
        if rgba is None:
            continue
        alpha = rgba[..., 3:4] * layer.opacity
        part = rgb[u0 - cu.start : u1 - cu.start, w0 - cw.start : w1 - cw.start]
        part[:] = part * (1.0 - alpha) + rgba[..., :3] * alpha
    return (rgb * 255.0 + 0.5).astype(np.uint8)


def export_slices(
    state: ViewerState,
    axis: int,
    indices,
    path: str | Path,
    crop: tuple[slice, slice, slice] | None = None,
    overlays: bool = True,
    multipage: bool = False,
    progress=None,
) -> list[Path]:
    """Write slices as TIFF files: RGB if an overlay is drawn (``overlays`` and
    :func:`draws_overlays`), else grey, one channel.

    ``path`` is the multi-page file (``multipage=True``), or else the folder and file name
    prefix: slice ``k`` goes to ``<path>_<k>.tif`` (``k`` zero-padded, the index in the
    volume). ``progress(done, total)`` is called after each slice; an exception raised in
    it stops the export. Returns the files written.
    """
    import tifffile

    indices = list(indices)
    path = Path(path)
    digits = max(4, len(str(state.shape[axis] - 1)))
    written: list[Path] = []
    colour = overlays and draws_overlays(state)
    photometric = "rgb" if colour else "minisblack"
    if multipage:
        path = path.with_suffix(".tif") if path.suffix.lower() not in (".tif", ".tiff") else path
        first = render_slice(state, axis, indices[0], crop, overlays, colour)
        big = first.nbytes * len(indices) > 2**32 - 2**25
        with tifffile.TiffWriter(path, bigtiff=big) as tif:
            for done, k in enumerate(indices, start=1):
                image = first if done == 1 else render_slice(state, axis, k, crop, overlays, colour)
                tif.write(image, photometric=photometric, contiguous=True)
                if progress is not None:
                    progress(done, len(indices))
        return [path]
    stem = path.with_suffix("") if path.suffix.lower() in (".tif", ".tiff") else path
    for done, k in enumerate(indices, start=1):
        out = stem.parent / f"{stem.name}_{k:0{digits}d}.tif"
        image = render_slice(state, axis, k, crop, overlays, colour)
        tifffile.imwrite(out, image, photometric=photometric)
        written.append(out)
        if progress is not None:
            progress(done, len(indices))
    return written


class _Stopped(Exception):
    pass


class ExportDialog(QDialog):
    """Export → Slices as TIFF."""

    def __init__(self, state: ViewerState, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Export slices as TIFF")
        self.state = state
        self.written: list[Path] = []
        self.info = QLabel()  # first: the range signals below already update it
        self.info.setStyleSheet("color: gray")
        self.info.setWordWrap(True)

        self.plane = QComboBox()
        for a, name in enumerate(_PLANES):
            self.plane.addItem(f"{name}  (normal to {AXES[a]})", a)
        self.plane.currentIndexChanged.connect(self._plane_changed)

        self.region = QComboBox()
        self.region.addItem("Whole volume", None)
        for roi in state.rois:
            self.region.addItem(f"Region: {roi.name}", roi)
        self.region.currentIndexChanged.connect(self._plane_changed)

        self.current = QRadioButton("Slice shown")
        self.all = QRadioButton("All slices")
        self.some = QRadioButton("Slices")
        self.first, self.last = QSpinBox(), QSpinBox()
        for spin in (self.first, self.last):
            spin.valueChanged.connect(self._range_changed)
        group = QButtonGroup(self)
        for b in (self.current, self.all, self.some):
            group.addButton(b)
            b.toggled.connect(self._range_changed)
        self.current.setChecked(True)
        some = QHBoxLayout()
        some.addWidget(self.some)
        some.addWidget(self.first)
        some.addWidget(QLabel("to"))
        some.addWidget(self.last)
        some.addStretch(1)
        ranges = QVBoxLayout()
        ranges.addWidget(self.current)
        ranges.addWidget(self.all)
        ranges.addLayout(some)

        self.overlays = QCheckBox("Draw the results shown over the slices")
        self.overlays.setChecked(True)
        self.overlays.toggled.connect(self._range_changed)
        self.one_file = QRadioButton("One multi-page TIFF")
        self.per_slice = QRadioButton("One TIFF per slice")
        files = QButtonGroup(self)
        files.addButton(self.one_file)
        files.addButton(self.per_slice)
        self.per_slice.setChecked(True)
        self.one_file.toggled.connect(self._suggest_path)

        self.path = QLineEdit()
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        path_row = QHBoxLayout()
        path_row.addWidget(self.path, 1)
        path_row.addWidget(browse)

        form = QFormLayout()
        form.addRow("Plane", self.plane)
        form.addRow("Extent", self.region)
        form.addRow("Range", ranges)
        form.addRow("", self.overlays)
        form.addRow("Files", self.per_slice)
        form.addRow("", self.one_file)
        form.addRow("Save to", path_row)
        form.addRow(self.info)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.export)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)
        self._plane_changed()
        self._suggest_path()

    # --- form ---------------------------------------------------------------------------

    def axis(self) -> int:
        return self.plane.currentData()

    def crop(self) -> tuple[slice, slice, slice] | None:
        roi = self.region.currentData()
        return None if roi is None else roi.bounds(self.state.shape)

    def _span(self) -> tuple[int, int]:
        """Slices ``[start, stop)`` along the axis: the region's, or the volume's."""
        crop = self.crop()
        if crop is None:
            return 0, self.state.shape[self.axis()]
        s = crop[self.axis()]
        return s.start, s.stop

    def indices(self) -> list[int]:
        start, stop = self._span()
        if self.current.isChecked():
            k = self.state.slices[self.axis()]
            return [k] if start <= k < stop else []
        if self.all.isChecked():
            return list(range(start, stop))
        return list(range(self.first.value(), self.last.value() + 1))

    def _plane_changed(self) -> None:
        start, stop = self._span()
        for s in (self.first, self.last):
            s.setRange(start, max(start, stop - 1))
        self.first.setValue(start)
        self.last.setValue(max(start, stop - 1))
        self._range_changed()

    def _range_changed(self) -> None:
        for w in (self.first, self.last):
            w.setEnabled(self.some.isChecked())
        n = len(self.indices())
        shape = self.state.shape
        ua, wa = in_plane_axes(self.axis())
        crop = self.crop() or tuple(slice(0, m) for m in shape)
        h, w = crop[ua].stop - crop[ua].start, crop[wa].stop - crop[wa].start
        a = AXES[self.axis()]
        text = f"{n} slice{'s' if n != 1 else ''} of {w} × {h} pixels"
        if n == 0 and self.current.isChecked():
            text = (
                f"The slice shown ({a} = {self.state.slices[self.axis()]}) is outside the extent."
            )
        overlays = getattr(self, "overlays", None)  # None while the dialog is built
        colour = (overlays is None or overlays.isChecked()) and draws_overlays(self.state)
        kind = "RGB, 8 bits" if colour else "grey, 8 bits (nothing drawn over it)"
        self.info.setText(f"{text}; {kind}, one pixel per voxel.")

    def _suggest_path(self) -> None:
        text = self.path.text().strip()
        base = Path(text).with_suffix("") if text else Path.home() / "slices"
        self.path.setText(str(base.with_suffix(".tif")) if self.one_file.isChecked() else str(base))

    def _browse(self) -> None:
        if self.one_file.isChecked():
            path, _ = QFileDialog.getSaveFileName(
                self, "Multi-page TIFF", self.path.text(), "TIFF (*.tif *.tiff)"
            )
        else:
            path, _ = QFileDialog.getSaveFileName(
                self, "Folder and name of the files (name_0000.tif, ...)", self.path.text()
            )
        if path:
            self.path.setText(path)

    # --- export -------------------------------------------------------------------------

    def export(self) -> None:
        indices = self.indices()
        text = self.path.text().strip()
        if not indices or not text:
            QMessageBox.warning(self, "Export", "Nothing to export, or no file name.")
            return
        path = Path(text)
        if not path.parent.is_dir():
            QMessageBox.warning(self, "Export", f"No such folder: {path.parent}")
            return
        dialog = QProgressDialog("Writing slices...", "Stop", 0, len(indices), self)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(300)

        def progress(done, total):
            dialog.setValue(done)
            QApplication.processEvents()
            if dialog.wasCanceled():
                raise _Stopped

        try:
            self.written = export_slices(
                self.state,
                self.axis(),
                indices,
                path,
                crop=self.crop(),
                overlays=self.overlays.isChecked(),
                multipage=self.one_file.isChecked(),
                progress=progress,
            )
        except _Stopped:
            dialog.close()
            return
        except OSError as exc:
            dialog.close()
            QMessageBox.critical(self, "Export", f"Could not write: {exc}")
            return
        dialog.close()
        self.accept()
