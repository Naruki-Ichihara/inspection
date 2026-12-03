"""Regions of interest: boxes, cylinders and polygonal prisms.

Every region is a prism: a cross-section in the plane normal to one array axis, extruded
along that axis over a range of slices. A box is a rectangular prism (and needs no axis).

Coordinates are in voxels, continuous: voxel ``j`` spans ``[j, j + 1)`` along its axis,
and a voxel belongs to the region when its centre does. The cross-section of a cylinder
or prism uses the two remaining axes in array order, ``(u, w)``:

=====  ============
axis   ``(u, w)``
=====  ============
0 (z)  ``(y, x)``
1 (y)  ``(z, x)``
2 (x)  ``(z, y)``
=====  ============

Analysis runs on :meth:`Roi.crop`: a view of the region's bounding box (no copy) and a
boolean mask of the same shape. The mask is the 2D cross-section broadcast along the axis,
so it costs one cross-section of memory however long the region is.

Examples
--------
>>> import numpy as np
>>> from inspection.roi import Box, Cylinder
>>> vol = np.zeros((10, 20, 30))
>>> sub, mask = Box("a", z=(2, 8), y=(0, 20), x=(5, 15)).crop(vol)
>>> sub.shape, bool(mask.all())
((6, 20, 10), True)
>>> sub, mask = Cylinder("b", axis=0, range=(0, 10), center=(10, 15), radius=5).crop(vol)
>>> sub.shape, int(mask[0].sum())
((10, 10, 10), 80)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import numpy as np

__all__ = [
    "Box",
    "Cylinder",
    "Prism",
    "Roi",
    "from_dict",
    "in_plane_axes",
    "load_rois",
    "save_rois",
    "to_dict",
]

Range = tuple[int, int]


def in_plane_axes(axis: int) -> tuple[int, int]:
    """The two array axes ``(u, w)`` of a cross-section normal to ``axis``."""
    return tuple(a for a in range(3) if a != axis)


def _clip(lo: float, hi: float, n: int) -> tuple[int, int]:
    return max(0, min(n, int(np.floor(lo)))), max(0, min(n, int(np.ceil(hi))))


@dataclass(frozen=True)
class Roi:
    """Base of the regions; ``name`` labels it in the viewer."""

    name: str

    # --- provided by each shape: ``axis`` (the extrusion axis) and ``range`` (slices
    # ``[start, stop)`` along it), plus the two methods below ---------------------------

    def section_bounds(self) -> tuple[float, float, float, float]:
        """``(u0, u1, w0, w1)``: the cross-section's extent, in voxels."""
        raise NotImplementedError

    def _section_mask(self, u: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Inside test for voxel centres ``u[:, None]``, ``w[None, :]``."""
        raise NotImplementedError

    # --- shared ---------------------------------------------------------------------------

    def bounds(self, shape: tuple[int, int, int]) -> tuple[slice, slice, slice]:
        """Bounding box of the region within a volume of ``shape``, as slices."""
        u0, u1, w0, w1 = self.section_bounds()
        ua, wa = in_plane_axes(self.axis)
        out = [slice(0, 0)] * 3
        out[self.axis] = slice(*_clip(*self.range, shape[self.axis]))
        out[ua] = slice(*_clip(u0, u1, shape[ua]))
        out[wa] = slice(*_clip(w0, w1, shape[wa]))
        return tuple(out)

    def section(self, shape: tuple[int, int, int]) -> np.ndarray:
        """The cross-section mask over the bounding box, a 2D boolean ``(u, w)`` array."""
        b = self.bounds(shape)
        ua, wa = in_plane_axes(self.axis)
        return _section_cached(self, b[ua].start, b[ua].stop, b[wa].start, b[wa].stop)

    def mask(self, shape: tuple[int, int, int]) -> np.ndarray:
        """Boolean mask over the bounding box (a read-only broadcast view)."""
        b = self.bounds(shape)
        sec = self.section(shape)
        sizes = [s.stop - s.start for s in b]
        expanded = np.expand_dims(sec, self.axis)
        return np.broadcast_to(expanded, sizes)

    def crop(self, volume: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The region of ``volume``: a view of its bounding box and the mask over it."""
        b = self.bounds(volume.shape)
        return volume[b], self.mask(volume.shape)

    def slices(self, volume: np.ndarray, axis: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The region's slices normal to ``axis`` (default its own axis) and their mask.

        Returns the stack ``(n, H, W)``, a view of the bounding box with ``axis`` moved
        first, and its mask: the cross-section ``(H, W)`` along the region's own axis, or
        ``(n, H, W)`` (a read-only view, one mask per slice) along another axis.
        """
        axis = self.axis if axis is None else int(axis)
        if axis not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1 or 2, got {axis}")
        stack = np.moveaxis(volume[self.bounds(volume.shape)], axis, 0)
        if axis == self.axis:
            return stack, self.section(volume.shape)
        return stack, np.moveaxis(self.mask(volume.shape), axis, 0)

    def voxel_count(self, shape: tuple[int, int, int]) -> int:
        """Number of voxels in the region."""
        b = self.bounds(shape)
        return int(self.section(shape).sum()) * (b[self.axis].stop - b[self.axis].start)


@cache
def _section_cached(roi: Roi, u0: int, u1: int, w0: int, w1: int) -> np.ndarray:
    u = np.arange(u0, u1) + 0.5
    w = np.arange(w0, w1) + 0.5
    sec = np.asarray(roi._section_mask(u, w), dtype=bool)
    sec = np.broadcast_to(sec, (u1 - u0, w1 - w0)).copy()
    sec.setflags(write=False)
    return sec


@dataclass(frozen=True)
class Box(Roi):
    """Axis-aligned box; each range is ``[start, stop)`` in voxels."""

    z: Range = (0, 0)
    y: Range = (0, 0)
    x: Range = (0, 0)

    @property
    def axis(self) -> int:
        return 0

    @property
    def range(self) -> Range:
        return self.z

    def section_bounds(self):
        return (*self.y, *self.x)

    def _section_mask(self, u, w):
        return np.ones((u.size, w.size), dtype=bool)

    @property
    def ranges(self) -> tuple[Range, Range, Range]:
        return (self.z, self.y, self.x)


@dataclass(frozen=True)
class Cylinder(Roi):
    """Circular cylinder along ``axis``; ``center`` is ``(u, w)``, ``radius`` in voxels."""

    axis: int = 0
    range: Range = (0, 0)
    center: tuple[float, float] = (0.0, 0.0)
    radius: float = 0.0

    def section_bounds(self):
        (cu, cw), r = self.center, self.radius
        return (cu - r, cu + r, cw - r, cw + r)

    def _section_mask(self, u, w):
        cu, cw = self.center
        return (u[:, None] - cu) ** 2 + (w[None, :] - cw) ** 2 <= self.radius**2

    def outline(self, n: int = 72) -> np.ndarray:
        """Points ``(u, w)`` around the circle, for drawing."""
        t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        cu, cw = self.center
        return np.column_stack([cu + self.radius * np.cos(t), cw + self.radius * np.sin(t)])


@dataclass(frozen=True)
class Prism(Roi):
    """Polygonal prism along ``axis``; ``vertices`` are ``(u, w)`` points in order."""

    axis: int = 0
    range: Range = (0, 0)
    vertices: tuple[tuple[float, float], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "vertices", tuple((float(u), float(w)) for u, w in self.vertices))

    def section_bounds(self):
        if len(self.vertices) < 3:
            return (0.0, 0.0, 0.0, 0.0)
        v = np.asarray(self.vertices)
        return (v[:, 0].min(), v[:, 0].max(), v[:, 1].min(), v[:, 1].max())

    def _section_mask(self, u, w):
        """Even-odd rule, row by row: where each edge crosses the row, fill between pairs."""
        out = np.zeros((u.size, w.size), dtype=bool)
        if len(self.vertices) < 3:
            return out
        v = np.asarray(self.vertices)
        a, b = v, np.roll(v, -1, axis=0)
        for i, uu in enumerate(u):
            crosses = (a[:, 0] <= uu) != (b[:, 0] <= uu)
            if not crosses.any():
                continue
            pa, pb = a[crosses], b[crosses]
            wc = np.sort(pa[:, 1] + (uu - pa[:, 0]) * (pb[:, 1] - pa[:, 1]) / (pb[:, 0] - pa[:, 0]))
            for lo, hi in zip(wc[0::2], wc[1::2], strict=False):
                out[i] |= (w >= lo) & (w < hi)
        return out


# --- files --------------------------------------------------------------------------------

_KINDS = {"box": Box, "cylinder": Cylinder, "prism": Prism}


def to_dict(roi: Roi) -> dict:
    """A region as plain data (JSON-ready): ``{"kind": ..., "name": ..., <fields>}``."""
    kind = next(k for k, cls in _KINDS.items() if type(roi) is cls)
    data = asdict(roi)
    for key, value in data.items():
        if isinstance(value, tuple):
            data[key] = json.loads(json.dumps(value))  # nested tuples -> lists
    return {"kind": kind, **data}


def from_dict(data: dict) -> Roi:
    """The region described by :func:`to_dict`'s output."""
    data = dict(data)
    kind = data.pop("kind", None)
    if kind not in _KINDS:
        raise ValueError(f"unknown region kind {kind!r}")
    cls = _KINDS[kind]
    fields = {}
    for key, value in data.items():
        if key == "vertices":
            value = tuple(tuple(v) for v in value)
        elif isinstance(value, list):
            value = tuple(value)
        fields[key] = value
    return cls(**fields)


def save_rois(path: str | Path, rois: list[Roi], shape: tuple[int, int, int] | None = None) -> None:
    """Write regions to a JSON file; ``shape`` (the volume's, in voxels) is recorded."""
    data = {
        "format": "inspection-regions",
        "version": 1,
        "volume_shape": None if shape is None else [int(n) for n in shape],
        "regions": [to_dict(r) for r in rois],
    }
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_rois(path: str | Path) -> tuple[list[Roi], tuple[int, int, int] | None]:
    """Regions from a file written by :func:`save_rois`, and the volume shape recorded."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != "inspection-regions":
        raise ValueError(f"{path}: not a regions file")
    shape = data.get("volume_shape")
    return [from_dict(d) for d in data["regions"]], None if shape is None else tuple(shape)
