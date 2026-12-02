"""Outlines of regions of interest, as polylines in VTK world coordinates.

World coordinates follow the volume's VTK image: ``(x, y, z) * spacing``, with voxel
``(k, j, i)`` spanning ``[i, i + 1) sx × [j, j + 1) sy × [k, k + 1) sz``.

* In 3D, a region is drawn as its cross-section at both ends of its range, joined by
  a few lines along its axis.
* In a 2D view, it is drawn where it cuts the slice shown: its cross-section when the
  view looks along the region's axis, otherwise the rectangles where the slice crosses it
  (computed from the voxel mask, so every shape is exact to the voxel).
"""

from __future__ import annotations

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData

from inspection.roi import Box, Cylinder, Prism, Roi, in_plane_axes

__all__ = ["PALETTE", "lines_2d", "lines_3d", "polydata"]

# Okabe-Ito (Wong) colours, as in the papers' figures
PALETTE = ("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7")


def _section_outline(roi: Roi) -> np.ndarray | None:
    """Closed outline ``(u, w)`` of the cross-section (first point repeated)."""
    if isinstance(roi, Box):
        u0, u1, w0, w1 = roi.section_bounds()
        pts = np.array([[u0, w0], [u0, w1], [u1, w1], [u1, w0]], float)
    elif isinstance(roi, Cylinder):
        pts = roi.outline()
    elif isinstance(roi, Prism):
        if len(roi.vertices) < 2:
            return None
        pts = np.asarray(roi.vertices, float)
    else:
        return None
    return np.vstack([pts, pts[:1]])


def _to_world(array_coords: np.ndarray, spacing) -> np.ndarray:
    """``(n, 3)`` points ``(z, y, x)`` in voxels -> VTK world ``(x, y, z)``."""
    sz, sy, sx = spacing
    z, y, x = array_coords[:, 0], array_coords[:, 1], array_coords[:, 2]
    return np.column_stack([x * sx, y * sy, z * sz])


def _place(axis: int, at: float, uw: np.ndarray) -> np.ndarray:
    """Points ``(u, w)`` of the plane normal to ``axis`` at coordinate ``at``, as (z, y, x)."""
    ua, wa = in_plane_axes(axis)
    out = np.empty((len(uw), 3))
    out[:, axis] = at
    out[:, ua] = uw[:, 0]
    out[:, wa] = uw[:, 1]
    return out


def lines_3d(roi: Roi, shape, spacing, closed: bool = True) -> list[np.ndarray]:
    """Polylines outlining ``roi`` in 3D (world coordinates)."""
    outline = _section_outline(roi)
    if outline is None:
        return []
    if not closed:
        outline = outline[:-1]
    r0, r1 = roi.range
    r0, r1 = max(0, r0), min(shape[roi.axis], r1)
    if r1 <= r0:
        return []
    lines = [_to_world(_place(roi.axis, r0, outline), spacing)]
    lines.append(_to_world(_place(roi.axis, r1, outline), spacing))
    if isinstance(roi, Cylinder):
        corners = outline[:: max(1, (len(outline) - 1) // 4)][:4]
    else:
        corners = outline[:-1] if closed else outline
    for p in corners:  # edges along the axis
        p = np.asarray(p, float)[None]
        ends = np.vstack([_place(roi.axis, r0, p), _place(roi.axis, r1, p)])
        lines.append(_to_world(ends, spacing))
    return lines


def _runs(row: np.ndarray) -> list[tuple[int, int]]:
    """``[start, stop)`` of each run of True."""
    padded = np.concatenate([[False], row, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return list(zip(edges[0::2], edges[1::2], strict=True))


def lines_2d(
    roi: Roi, shape, spacing, view_axis: int, index: int, closed: bool = True
) -> list[np.ndarray]:
    """Polylines where ``roi`` cuts slice ``index`` normal to ``view_axis`` (world coords).

    The points lie on the slice's centre plane, ``index + 0.5`` along ``view_axis``.
    """
    at = index + 0.5
    r0, r1 = roi.range
    if roi.axis == view_axis:
        if not r0 <= index < r1:
            return []
        outline = _section_outline(roi)
        if outline is None:
            return []
        if not closed:
            outline = outline[:-1]
        return [_to_world(_place(view_axis, at, outline), spacing)]

    # the slice crosses the extrusion: rectangles spanning the range along roi.axis
    b = roi.bounds(shape)
    lo, hi = b[roi.axis].start, b[roi.axis].stop
    if hi <= lo:
        return []
    ua, wa = in_plane_axes(roi.axis)
    start = b[view_axis].start
    if not start <= index < b[view_axis].stop:
        return []
    sec = roi.section(shape)
    if view_axis == ua:
        line, other, offset = sec[index - start, :], wa, b[wa].start
    else:
        line, other, offset = sec[:, index - start], ua, b[ua].start
    out = []
    for p, q in _runs(line):
        corners = np.zeros((5, 3))
        corners[:, view_axis] = at
        corners[:, roi.axis] = [lo, lo, hi, hi, lo]
        corners[:, other] = [offset + p, offset + q, offset + q, offset + p, offset + p]
        out.append(_to_world(corners, spacing))
    return out


def polydata(polylines: list[np.ndarray]) -> vtkPolyData:
    """VTK poly data holding the polylines."""
    data = vtkPolyData()
    if not polylines:
        return data
    points = np.vstack(polylines).astype(np.float64)
    vtk_points = vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points, deep=True))
    cells = []
    start = 0
    for line in polylines:
        n = len(line)
        cells.append(np.concatenate([[n], np.arange(start, start + n)]))
        start += n
    connectivity = np.concatenate(cells).astype(np.int64)
    lines = vtkCellArray()
    lines.ImportLegacyFormat(numpy_to_vtkIdTypeArray(connectivity, deep=True))
    data.SetPoints(vtk_points)
    data.SetLines(lines)
    return data
