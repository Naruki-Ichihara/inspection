"""Results to and from files: one result per ``.npz`` (compressed numpy archive).

The archive holds the result's arrays and, under ``meta``, a JSON string with the rest:

========== ================================================================================
kind       arrays
========== ================================================================================
orientation ``map_<name>`` (float32, NaN outside the region), ``mask``, ``mean_direction``,
            ``reference`` (if any)
classes     ``labels`` (uint8; InSegt)
objects     ``labels`` (int32; Otsu, tracked fibres), ``line_points``, ``line_offsets``
            (centre lines, if any), ``line_inferred`` (points added to connect
            fibres, if any)
========== ================================================================================

A classes or objects result may also hold ``input_<name>`` arrays: what its run needs to
be made again beyond its parameters (InSegt: the annotated slices, their annotations and
the marked fibre centres; :mod:`inspection.gui.runs`).

``meta`` records the kind, name, region, parameters, display settings, the volume shape the
result was made on (its arrays are in voxels of that volume, over ``bounds``) and the
region itself (:func:`inspection.roi.to_dict`), so it can be restored with the result.
Anyone can read the archive with ``numpy.load(path)`` and ``json.loads(str(f["meta"]))``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from inspection.gui.results import LabelLayer, ObjectLayer, ResultLayer
from inspection.orientation import OrientationMaps
from inspection.roi import Roi, from_dict, to_dict

__all__ = ["load_result", "save_result"]

_FORMAT = "inspection-result"


def _plain(value):
    """JSON-ready copies of numpy values, tuples and slices."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _bounds(b) -> list[list[int]]:
    return [[int(s.start), int(s.stop)] for s in b]


def save_result(
    path: str | Path,
    layer: ResultLayer | LabelLayer | ObjectLayer,
    volume_shape: tuple[int, int, int],
    roi: Roi | None = None,
) -> Path:
    """Write one result; ``roi`` is the region it was made on, stored with it."""
    path = Path(path)
    if path.suffix.lower() != ".npz":
        path = path.with_suffix(".npz")
    meta = {
        "format": _FORMAT,
        "version": 1,
        "name": layer.name,
        "region": layer.region,
        "params": _plain(layer.params),
        "color": layer.color,
        "shown": layer.shown,
        "opacity": layer.opacity,
        "volume_shape": [int(n) for n in volume_shape],
        "roi": None if roi is None else to_dict(roi),
    }
    arrays: dict[str, np.ndarray] = {}
    if isinstance(layer, ResultLayer):
        m = layer.maps
        meta.update(
            kind="orientation",
            bounds=_bounds(m.bounds),
            maps=list(m.maps),
            sigma=float(m.sigma),
            output=layer.output,
            colormaps=layer.colormaps,
            ranges=_plain(layer.ranges),
        )
        for name, values in m.maps.items():
            arrays[f"map_{name}"] = values
        arrays["mask"] = m.mask
        arrays["mean_direction"] = np.asarray(m.mean_direction)
        if m.reference is not None:
            arrays["reference"] = np.asarray(m.reference)
    elif isinstance(layer, LabelLayer):
        meta.update(kind="classes", bounds=_bounds(layer.bounds))
        meta.update(classes=list(layer.classes), colors=list(layer.colors))
        arrays["labels"] = layer.labels
    elif isinstance(layer, ObjectLayer):
        meta.update(
            kind="objects",
            bounds=_bounds(layer.bounds),
            summary=layer.summary,
            draw=layer.draw,
            stats=_plain(layer.stats),
        )
        arrays["labels"] = layer.labels
        if layer.lines is not None:
            arrays["line_points"], arrays["line_offsets"] = layer.lines
            if layer.inferred is not None:
                arrays["line_inferred"] = np.asarray(layer.inferred, bool)
    else:
        raise TypeError(f"cannot save a {type(layer).__name__}")
    for key, values in (getattr(layer, "inputs", None) or {}).items():
        arrays[f"input_{key}"] = values
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)
    return path


def load_result(
    path: str | Path, volume_shape: tuple[int, int, int] | None = None
) -> tuple[ResultLayer | LabelLayer | ObjectLayer, Roi | None]:
    """Read a result written by :func:`save_result`, and its region (None if not stored).

    Raises ValueError if the file is not a result, or if ``volume_shape`` is given and
    differs from the shape the result was made on.
    """
    with np.load(path, allow_pickle=False) as f:
        if "meta" not in f.files:
            raise ValueError(f"{path}: not an inspection result")
        meta = json.loads(str(f["meta"]))
        if meta.get("format") != _FORMAT:
            raise ValueError(f"{path}: not an inspection result")
        shape = tuple(meta["volume_shape"])
        if volume_shape is not None and tuple(volume_shape) != shape:
            raise ValueError(
                f"{Path(path).name} was made on a volume of {shape[2]} × {shape[1]} × "
                f"{shape[0]} voxels (x × y × z); the volume open is "
                f"{volume_shape[2]} × {volume_shape[1]} × {volume_shape[0]}"
            )
        bounds = tuple(slice(a, b) for a, b in meta["bounds"])
        common = dict(name=meta["name"], region=meta["region"], params=meta["params"])
        kind = meta["kind"]
        if kind == "orientation":
            maps = OrientationMaps(
                bounds=bounds,
                maps={name: f[f"map_{name}"] for name in meta["maps"]},
                mask=f["mask"],
                mean_direction=f["mean_direction"],
                reference=f["reference"] if "reference" in f.files else None,
                sigma=meta["sigma"],
            )
            layer = ResultLayer(
                **common,
                maps=maps,
                output=meta["output"],
                colormaps=meta["colormaps"],
                ranges={k: tuple(v) for k, v in meta["ranges"].items()},
            )
        elif kind == "classes":
            layer = LabelLayer(
                **common,
                bounds=bounds,
                labels=f["labels"],
                classes=meta["classes"],
                colors=meta["colors"],
            )
        elif kind == "objects":
            lines = None
            if "line_points" in f.files:
                lines = (f["line_points"], f["line_offsets"])
            stats = {
                row: {k: np.nan if v is None else v for k, v in st.items()}
                for row, st in meta["stats"].items()
            }
            layer = ObjectLayer(
                **common,
                bounds=bounds,
                labels=f["labels"],
                summary=meta["summary"],
                draw=meta["draw"],
                stats=stats,
                lines=lines,
                inferred=f["line_inferred"] if "line_inferred" in f.files else None,
            )
        else:
            raise ValueError(f"{path}: unknown result kind {kind!r}")
        inputs = {k[6:]: f[k] for k in f.files if k.startswith("input_")}
        if inputs:
            layer.inputs = inputs
    layer.color = meta["color"]
    layer.shown = meta["shown"]
    layer.opacity = meta["opacity"]
    roi = None if meta.get("roi") is None else from_dict(meta["roi"])
    return layer, roi
