"""A whole session in one file: the volume, its display, the regions and every result.

A scene (``.inscene``) is a zip archive:

================ ==========================================================================
entry            content
================ ==========================================================================
``scene.json``   format and version; the volume's shape and dtype; voxel spacing; display
                 window, slices and their visibility; the regions (:func:`inspection.roi.
                 to_dict`) with their colours and visibility; the result entries in order
``volume.npy``   the volume's voxels (``numpy.save``), stored or deflated
``results/*.npz`` one file per result, as :func:`~inspection.gui.result_io.save_result`
                 writes it (with its region)
================ ==========================================================================

Anyone can read it with :mod:`zipfile` and :mod:`numpy`; a result taken out of it opens
with File → Import results.
"""

from __future__ import annotations

import json
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

import inspection
from inspection.gui.plugins import PluginMissing
from inspection.gui.result_io import load_result, save_result
from inspection.gui.state import ViewerState
from inspection.roi import Roi, from_dict, to_dict

__all__ = ["SUFFIX", "Scene", "load_scene", "save_scene"]

SUFFIX = ".inscene"
_FORMAT = "inspection-scene"


@dataclass
class Scene:
    """What a scene file holds, read back."""

    volume: np.ndarray
    spacing: tuple[float, float, float]
    window: tuple[float, float]
    slices: list[int]
    visible: list[bool]
    rois: list[Roi] = field(default_factory=list)
    roi_visible: list[bool] = field(default_factory=list)
    roi_colors: list[str] = field(default_factory=list)
    results: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)
    """Why results were left out (they need a plugin not installed)."""


def save_scene(
    path: str | Path,
    state: ViewerState,
    compress: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Write the volume, display, regions and results of ``state`` to one file.

    ``compress`` deflates the volume (smaller, slower); the results are compressed
    anyway. ``progress(done, total)`` after the volume and each result.
    """
    if state.volume is None:
        raise ValueError("there is no volume to save")
    path = Path(path)
    if path.suffix.lower() != SUFFIX:
        path = path.with_suffix(SUFFIX)
    total = 1 + len(state.results)
    entries = []
    meta = {
        "format": _FORMAT,
        "version": 1,
        "inspection": inspection.__version__,
        "created": datetime.now().isoformat(timespec="seconds"),
        "volume": {"shape": list(state.volume.shape), "dtype": str(state.volume.dtype)},
        "spacing": [float(v) for v in state.spacing],
        "window": [float(v) for v in state.window],
        "slices": [int(v) for v in state.slices],
        "visible": [bool(v) for v in state.visible],
        "rois": [to_dict(r) for r in state.rois],
        "roi_visible": [bool(v) for v in state.roi_visible],
        "roi_colors": list(state.roi_colors),
        "results": entries,
    }
    tmp = path.with_name(path.name + ".part")  # an interrupted save leaves the old file
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
        info = zipfile.ZipInfo("volume.npy")
        info.compress_type = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
        with zf.open(info, "w", force_zip64=True) as f:
            np.save(f, np.ascontiguousarray(state.volume), allow_pickle=False)
        if progress is not None:
            progress(1, total)
        with tempfile.TemporaryDirectory() as td:
            for k, layer in enumerate(state.results):
                roi = next((r for r in state.rois if r.name == layer.region), None)
                written = save_result(Path(td) / f"{k:03d}.npz", layer, state.volume.shape, roi)
                name = f"results/{k:03d}.npz"
                zf.write(written, name, compress_type=zipfile.ZIP_STORED)  # npz: compressed
                entries.append({"file": name, "name": layer.name})
                if progress is not None:
                    progress(2 + k, total)
        zf.writestr("scene.json", json.dumps(meta, indent=1))
    tmp.replace(path)
    return path


def scene_volume_nbytes(path: str | Path) -> int:
    """Bytes of the volume of a scene once read (its uncompressed ``volume.npy``), without
    reading it; 0 if the file is not a scene."""
    try:
        with zipfile.ZipFile(path) as zf:
            return int(zf.getinfo("volume.npy").file_size)
    except (OSError, KeyError, zipfile.BadZipFile):
        return 0


def load_scene(path: str | Path, progress: Callable[[int, int], None] | None = None) -> Scene:
    """Read a scene written by :func:`save_scene`.

    Raises ValueError if the file is not a scene.
    """
    path = Path(path)
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{path.name}: not a scene") from exc
    with zf:
        if "scene.json" not in zf.namelist():
            raise ValueError(f"{path.name}: not a scene")
        meta = json.loads(zf.read("scene.json"))
        if meta.get("format") != _FORMAT:
            raise ValueError(f"{path.name}: not a scene")
        total = 1 + len(meta["results"])
        with zf.open("volume.npy") as f:
            volume = np.load(f, allow_pickle=False)
        if progress is not None:
            progress(1, total)
        shape = tuple(volume.shape)
        results, skipped = [], []
        with tempfile.TemporaryDirectory() as td:
            for k, entry in enumerate(meta["results"]):
                target = Path(td) / f"{k:03d}.npz"
                target.write_bytes(zf.read(entry["file"]))
                try:
                    layer, _ = load_result(target, shape)
                except PluginMissing as exc:
                    skipped.append(str(exc))
                else:
                    results.append(layer)
                if progress is not None:
                    progress(2 + k, total)
    rois = [from_dict(r) for r in meta["rois"]]
    return Scene(
        volume=volume,
        spacing=tuple(meta["spacing"]),
        window=tuple(meta["window"]),
        slices=list(meta["slices"]),
        visible=list(meta["visible"]),
        rois=rois,
        roi_visible=list(meta.get("roi_visible", [True] * len(rois))),
        roi_colors=list(meta.get("roi_colors", [])),
        results=results,
        skipped=skipped,
        meta=meta,
    )
