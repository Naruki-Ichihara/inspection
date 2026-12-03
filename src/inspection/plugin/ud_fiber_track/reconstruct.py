"""A clean 3D image of the fibres, redrawn from their centre lines and diameter.

Every fibre is a cylinder of the diameter around its centre line. A voxel of a z slice
belongs to a fibre when its distance to the fibre's axis there (the line through the
centre point of that slice along the local tangent) is at most half the diameter, so a
tilted fibre cuts the slice as an ellipse, ``d / cos(theta)`` long in the direction of the
tilt. Where cylinders overlap, a voxel goes to the nearest axis. With a ``gap``, voxels
closer than ``gap / 2`` to the boundary between two fibres (where their axis distances
differ by less than ``gap``) are left as matrix, so touching fibres stay apart.

Coordinates are those of :mod:`.tracking`: the stack ``(slice, row, column)``, slice
``k`` at ``k + 0.5``, voxels taken as cubes.

Examples
--------
>>> import numpy as np
>>> from inspection.plugin.ud_fiber_track.reconstruct import reconstruct
>>> k = np.arange(4) + 0.5
>>> centres = np.column_stack([k, np.full(4, 5.0), np.full(4, 5.0)])
>>> labels = reconstruct(centres, np.array([0, 4]), (4, 10, 10), diameter=4.0)
>>> int((labels[0] == 1).sum())  # a disk of diameter 4 on the pixel grid
12
"""

from __future__ import annotations

from collections.abc import Callable

import numba
import numpy as np

__all__ = ["reconstruct", "volume_fraction"]


def _resampled(centres: np.ndarray, offsets: np.ndarray):
    """Every line at every slice it spans (gaps interpolated), with its unit tangent:
    ``(slice index, row, column, t_slice, t_row, t_column, line)`` rows."""
    rows = []
    for i in range(len(offsets) - 1):
        p = centres[offsets[i] : offsets[i + 1]]
        if len(p) == 0:
            continue
        k0, k1 = int(np.floor(p[0, 0])), int(np.floor(p[-1, 0]))
        ks = np.arange(k0, k1 + 1)
        r = np.interp(ks + 0.5, p[:, 0], p[:, 1])
        c = np.interp(ks + 0.5, p[:, 0], p[:, 2])
        if len(ks) > 1:
            dr, dc = np.gradient(r), np.gradient(c)
        else:
            dr = dc = np.zeros(1)
        norm = np.sqrt(1.0 + dr * dr + dc * dc)
        line = np.full(len(ks), i)
        rows.append(np.column_stack([ks, r, c, 1 / norm, dr / norm, dc / norm, line]))
    return np.vstack(rows) if rows else np.zeros((0, 7))


@numba.njit(cache=True)
def _draw(pts, k0, k1, h, w, radius, gap, out):  # pragma: no cover - compiled
    n = k1 - k0
    best = np.full((n, h, w), np.inf)
    second = np.full((n, h, w), np.inf)
    owner = np.zeros((n, h, w), np.int32)
    for q in range(pts.shape[0]):
        k = int(pts[q, 0])
        if k < k0 or k >= k1:
            continue
        r, c = pts[q, 1], pts[q, 2]
        tk, tr, tc = pts[q, 3], pts[q, 4], pts[q, 5]
        label = int(pts[q, 6]) + 1
        reach = radius / max(tk, 0.2) + 1.0 + gap  # the ellipse's long half-axis
        r0, r1 = max(0, int(r - reach)), min(h, int(r + reach) + 1)
        c0, c1 = max(0, int(c - reach)), min(w, int(c + reach) + 1)
        for y in range(r0, r1):
            for x in range(c0, c1):
                vr, vc = y + 0.5 - r, x + 0.5 - c
                along = vr * tr + vc * tc  # the voxel's offset in slice: (0, vr, vc)
                d2 = vr * vr + vc * vc - along * along
                d = np.sqrt(max(d2, 0.0))
                j = k - k0
                if d < best[j, y, x]:
                    second[j, y, x] = best[j, y, x]
                    best[j, y, x] = d
                    owner[j, y, x] = label
                elif d < second[j, y, x]:
                    second[j, y, x] = d
    for j in range(n):
        for y in range(h):
            for x in range(w):
                d = best[j, y, x]
                if d <= radius and second[j, y, x] - d >= gap:
                    out[j, y, x] = owner[j, y, x]


def reconstruct(
    centres: np.ndarray,
    offsets: np.ndarray,
    shape: tuple[int, int, int],
    diameter: float,
    gap: float = 0.0,
    slices: tuple[int, int] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Fibre labels redrawn from the centre lines: ``int32``, line ``i`` as ``i + 1``.

    Parameters
    ----------
    centres, offsets
        The centre lines, points ``(slice, row, column)`` in the stack's voxels.
    shape
        ``(n, H, W)`` of the stack.
    diameter
        Fibre diameter [voxels].
    gap
        Least width of matrix kept between touching fibres [voxels]; 0: they touch.
    slices
        ``(k0, k1)``: only these slices (e.g. one, for a preview); default all.
    progress
        ``progress(done, total)`` per block of slices.

    Returns
    -------
    numpy.ndarray
        ``(k1 - k0, H, W)`` labels, 0 for the matrix.
    """
    if diameter <= 0:
        raise ValueError(f"diameter must be > 0, got {diameter}")
    if gap < 0:
        raise ValueError(f"gap must be >= 0, got {gap}")
    n, h, w = shape
    k0, k1 = (0, n) if slices is None else slices
    pts = _resampled(np.asarray(centres, np.float64), np.asarray(offsets, np.int64))
    out = np.zeros((k1 - k0, h, w), np.int32)
    block = 16
    starts = list(range(k0, k1, block))
    for done, a in enumerate(starts, start=1):
        b = min(k1, a + block)
        sel = pts[(pts[:, 0] >= a) & (pts[:, 0] < b)]
        _draw(sel, a, b, h, w, diameter / 2.0, float(gap), out[a - k0 : b - k0])
        if progress is not None:
            progress(done, len(starts))
    return out


def volume_fraction(labels: np.ndarray) -> float:
    """The fibre volume fraction of reconstructed labels: the share of fibre voxels."""
    return float(np.count_nonzero(labels)) / max(1, labels.size)
