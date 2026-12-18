"""Checking tracked fibres against the orientation and the fibre volume fraction, and
mending them.

The fibres are centre lines in the coordinates of :mod:`.tracking`: a stack sliced
normal to the fibres, points ``(slice, row, column)`` with the slice coordinate
``k + 0.5`` for slice ``k``, line ``i`` being ``centres[offsets[i]:offsets[i + 1]]``
(each line in slice order, possibly skipping slices). The orientation enters as a
:data:`~inspection.plugin.ud_fiber_track.tracking.Drift`, the shift per slice of a fibre's centre
(e.g. :func:`~inspection.plugin.ud_fiber_track.tracking.drift_from_angles`).

Checks
------
* :func:`mismatch_angles`: the angle between each line's direction (its smoothed tangent)
  and the drift, point by point: where a line leaves the direction of the fibres around it.
* :func:`local_vf` and :func:`tracks_vf`: the fibre volume fraction of a slice in a square
  window, from a binary segmentation (the fraction of fibre pixels) and from the lines
  (their number in the window times the nominal cross-section ``pi d^2 / 4``). Where the
  segmentation holds more fibre than the lines, fibres are missing.

Mending
-------
* :func:`dedupe`: where two lines follow one fibre in a slice (closer than half a
  diameter), the shorter one gives way: its points there are removed.
* :func:`bridge`: a line ending within ``max_gap`` slices before another starts, near where
  it was heading, is joined to it, the skipped slices filled in linearly; so is a line
  overlapping another for up to ``max_overlap`` slices (one fibre followed twice, a few
  pixels apart), the overlap taken from the later line.
* :func:`realign`: runs of points whose direction mismatches are redrawn along the drift
  from the last good point, the remaining error spread linearly so that the run meets the
  next good point.
* :func:`extend`: for fibres known to be continuous, every line is grown beyond its ends
  in the same way, until it meets another line or leaves the stack; :func:`bridge` then
  joins the lines that meet.
* :func:`fill`: in slices every ``seed_every``, new fibres are seeded at the centres of
  fibre pixels (maxima of their distance to the background) where the deficit of fibre
  volume fraction is largest, at least ``min_distance`` from every line, and grown slice
  by slice both ways: along the drift, each step drawn towards the centroid of the fibre
  pixels within half a diameter, while they stay on fibre pixels and clear of the other
  lines.

* :func:`fit_bezier` replaces each line by a Bézier curve of a few control points along
  the slices (fibres are nearly straight), sampled at every slice;
  :func:`remove_short` drops lines shorter than a length, except those cut by the
  boundary of the stack.

* :func:`close_ends` (for fibres known to run through): every end left inside is joined
  to a later start, however far, by a cubic meeting both lines' slopes, or else carried
  on along the drift to the boundary; the points it adds are marked as inferred.

:func:`render` draws lines as disks of the nominal diameter, one label per line.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .tracking import Drift, smooth_centres

__all__ = [
    "bridge",
    "close_ends",
    "common_slope",
    "dedupe",
    "extend",
    "fit_bezier",
    "remove_short",
    "fill",
    "local_vf",
    "mismatch_angles",
    "realign",
    "render",
    "tracks_vf",
]


# --- helpers --------------------------------------------------------------------------------


def _lines(centres, offsets) -> list[np.ndarray]:
    return [centres[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)]


def _pack(lines: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    lines = [ln for ln in lines if len(ln)]
    if not lines:
        return np.zeros((0, 3)), np.zeros(1, np.int64)
    sizes = np.array([len(ln) for ln in lines], np.int64)
    return np.vstack(lines).astype(np.float64), np.concatenate([[0], np.cumsum(sizes)])


def _shift(drift: Drift | None, k: int, pts: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """The shift per slice at points ``(m, 2)`` of slice ``k``: the drift, else fallback."""
    out = np.array(fallback, dtype=np.float64, copy=True).reshape(-1, 2)
    if drift is not None and len(pts):
        du, dw = drift(int(k), pts[:, 0], pts[:, 1])
        ok = np.isfinite(du) & np.isfinite(dw)
        out[ok, 0], out[ok, 1] = du[ok], dw[ok]
    return out


def _recentre(binary: np.ndarray, q: np.ndarray, radius: float) -> np.ndarray:
    """``q`` moved to the centroid of the fibre pixels within ``radius`` (at most
    ``radius / 2`` away); unchanged if there are none."""
    h, w = binary.shape
    r0, r1 = max(0, int(q[0] - radius)), min(h, int(q[0] + radius) + 1)
    c0, c1 = max(0, int(q[1] - radius)), min(w, int(q[1] + radius) + 1)
    if r0 >= r1 or c0 >= c1:
        return q
    rr = np.arange(r0, r1)[:, None] + 0.5
    cc = np.arange(c0, c1)[None, :] + 0.5
    near = ((rr - q[0]) ** 2 + (cc - q[1]) ** 2 <= radius * radius) & binary[r0:r1, c0:c1]
    if not near.any():
        return q
    target = np.array([np.broadcast_to(rr, near.shape)[near].mean(),
                       np.broadcast_to(cc, near.shape)[near].mean()])  # fmt: skip
    move = target - q
    norm = np.hypot(*move)
    return q + move * min(1.0, radius / 2.0 / norm) if norm > 0 else q


def _window(size: float) -> int:
    return max(1, int(round(size)) | 1)  # odd


# --- checks ---------------------------------------------------------------------------------


def _mean(values: np.ndarray, window: float) -> np.ndarray:
    """Mean over a square window centred on each pixel, of the part inside the image."""
    size = _window(window)
    total = ndimage.uniform_filter(values.astype(np.float32), size=size, mode="constant")
    inside = ndimage.uniform_filter(np.ones(values.shape, np.float32), size=size, mode="constant")
    return total / inside


def local_vf(binary: np.ndarray, window: float) -> np.ndarray:
    """Fraction of fibre pixels of a 2D binary slice in a square window centred on each
    pixel (the part of it inside the image), ``(H, W)`` float32."""
    return _mean(np.asarray(binary, dtype=np.float32), window)


def tracks_vf(
    points: np.ndarray, shape: tuple[int, int], diameter: float, window: float
) -> np.ndarray:
    """Fibre volume fraction of a slice from the lines crossing it: their number in a
    square window centred on each pixel times ``pi diameter^2 / 4``, over the window's
    area (the part inside the image); ``points`` are ``(m, 2)`` ``(row, column)``."""
    h, w = shape
    count = np.zeros(shape, np.float32)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    r = np.floor(pts[:, 0]).astype(int)
    c = np.floor(pts[:, 1]).astype(int)
    ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    np.add.at(count, (r[ok], c[ok]), 1.0)
    return (_mean(count, window) * (np.pi * diameter**2 / 4.0)).astype(np.float32)


def mismatch_angles(
    centres: np.ndarray, offsets: np.ndarray, drift: Drift, sigma: float = 2.0
) -> np.ndarray:
    """Angle [deg] between each line's direction and the drift, at every point.

    The direction is the tangent of the line smoothed with ``sigma`` slices
    (:func:`~inspection.plugin.ud_fiber_track.tracking.smooth_centres`), from the
    neighbouring points; the drift ``(d_row, d_col)`` per slice is the direction
    ``(1, d_row, d_col)``.
    NaN where the drift is unknown or a line has a single point.
    """
    centres = np.asarray(centres, dtype=np.float64)
    smooth = smooth_centres(centres, offsets, sigma)
    out = np.full(centres.shape[0], np.nan)
    for i in range(len(offsets) - 1):
        a, b = offsets[i], offsets[i + 1]
        if b - a < 2:
            continue
        p = smooth[a:b]
        t = np.gradient(p, p[:, 0], axis=0)  # per slice: (1, d_row, d_col)
        for k in np.unique(np.floor(p[:, 0]).astype(int)):
            sel = np.flatnonzero(np.floor(p[:, 0]).astype(int) == k)
            du, dw = drift(int(k), p[sel, 1], p[sel, 2])
            d = np.column_stack([np.ones(sel.size), du, dw])
            tt = t[sel]
            cos = np.abs((tt * d).sum(1)) / (np.linalg.norm(tt, axis=1) * np.linalg.norm(d, axis=1))
            out[a + sel] = np.degrees(np.arccos(np.clip(cos, 0.0, 1.0)))
    return out


# --- mending --------------------------------------------------------------------------------


def dedupe(
    centres: np.ndarray, offsets: np.ndarray, distance: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """Remove the points where two lines follow one fibre.

    In each slice, of two points of different lines closer than ``distance`` (e.g. half a
    fibre diameter: the centres of two fibres are about a diameter apart), the one of the
    shorter line is removed. A line losing points in its middle is split there; pieces
    of a single point are dropped. The pieces left can be joined with :func:`bridge`.

    Returns
    -------
    centres, offsets, removed
        The lines, and the number of points removed.
    """
    centres = np.asarray(centres, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.int64)
    sizes = np.diff(offsets)
    owner = np.repeat(np.arange(len(sizes)), sizes)
    drop = np.zeros(len(centres), bool)
    k = np.floor(centres[:, 0]).astype(np.int64)
    order = np.argsort(k, kind="stable")
    _, first = np.unique(k[order], return_index=True)
    for idx in np.split(order, first[1:]):
        if idx.size < 2:
            continue
        for a, b in cKDTree(centres[idx, 1:]).query_pairs(distance - 1e-9):
            i, j = idx[a], idx[b]
            if drop[i] or drop[j] or owner[i] == owner[j]:
                continue
            si, sj = sizes[owner[i]], sizes[owner[j]]
            drop[i if (si, -owner[i]) < (sj, -owner[j]) else j] = True
    pieces = []
    for ln, gone in zip(_lines(centres, offsets), _lines(drop, offsets), strict=True):
        if not gone.any():
            pieces.append(ln)
            continue
        runs = np.split(np.arange(len(ln)), np.flatnonzero(np.diff(gone.astype(np.int8))) + 1)
        pieces.extend(ln[r] for r in runs if not gone[r[0]] and len(r) > 1)
    c, o = _pack(pieces)
    return c, o, int(drop.sum())


def bridge(
    centres: np.ndarray,
    offsets: np.ndarray,
    max_gap: int = 5,
    max_distance: float = 3.0,
    drift: Drift | None = None,
    max_overlap: int = 5,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Join the pieces of broken lines: an end and the start of a later line, apart by up
    to ``max_gap`` skipped slices or overlapping by up to ``max_overlap`` slices.

    Across a gap, the end of a line is carried forward along the drift (or its own last
    motion where the drift is unknown) to the slice where the other line starts; if that
    start is within ``max_distance * sqrt(slices)`` the two are candidates. Where the
    pieces meet in one slice or overlap (the second starting no later than the first
    ends, but ending after it), the first line's point at the second's first slice must be
    within ``max_distance`` of it. Candidates are joined one to one, the nearest first:
    the skipped slices get points on the straight segment between, and an overlap keeps
    the second line's points.

    Returns
    -------
    centres, offsets, joins
    """
    lines = _lines(np.asarray(centres, dtype=np.float64), offsets)
    n = len(lines)
    if n < 2:
        return np.asarray(centres, float), np.asarray(offsets), 0
    ends = np.array([ln[-1] for ln in lines])
    starts = np.array([ln[0] for ln in lines])
    own = np.zeros((n, 2))  # last motion per slice
    for i, ln in enumerate(lines):
        if len(ln) >= 2:
            seg = ln[-min(len(ln), 4) :]
            own[i] = (seg[-1, 1:] - seg[0, 1:]) / max(seg[-1, 0] - seg[0, 0], 1e-9)
    tree = cKDTree(starts[:, 1:])
    pairs = []
    for i in range(n):
        k_end = ends[i, 0]
        step = _shift(drift, int(np.floor(k_end)), ends[i : i + 1, 1:], own[i])[0]
        reach = max_distance * np.sqrt(max_gap + 1)
        far = np.hypot(*(step * (max_gap + 1))) + reach + max_distance
        for j in tree.query_ball_point(ends[i, 1:], far):
            gap = starts[j, 0] - k_end
            if j == i or not -max_overlap <= gap <= max_gap + 1.0:
                continue
            if starts[j, 0] <= starts[i, 0] or ends[j, 0] <= k_end:
                continue  # j must start after i starts and end after i ends
            if gap >= 1.0:
                predicted = ends[i, 1:] + step * gap
                limit = max_distance * np.sqrt(gap)
            else:  # meeting or overlapping: i's point at j's first slice
                at = np.flatnonzero(np.abs(lines[i][:, 0] - starts[j, 0]) < 0.5)
                predicted = lines[i][at[0], 1:] if at.size else ends[i, 1:]
                limit = max_distance
            d = float(np.hypot(*(starts[j, 1:] - predicted)))
            if d <= limit:
                pairs.append((d, i, j))
    pairs.sort()
    nxt = np.full(n, -1)
    prv = np.full(n, -1)
    for _d, i, j in pairs:
        if nxt[i] < 0 and prv[j] < 0:
            nxt[i], prv[j] = j, i
    joined = []
    for i in range(n):
        if prv[i] >= 0:
            continue
        parts, j = [lines[i]], nxt[i]
        while j >= 0:
            b = lines[j][0]
            parts[-1] = parts[-1][parts[-1][:, 0] < b[0] - 0.5]  # drop an overlap
            while parts and len(parts[-1]) == 0:
                parts.pop()
            a = parts[-1][-1]
            ks = np.arange(a[0] + 1.0, b[0] - 0.5, 1.0)  # the skipped slices
            if ks.size:
                t = ((ks - a[0]) / (b[0] - a[0]))[:, None]
                parts.append(np.column_stack([ks, a[1:] + t * (b[1:] - a[1:])]))
            parts.append(lines[j])
            j = nxt[j]
        joined.append(np.vstack(parts))
    c, o = _pack(joined)
    return c, o, int((nxt >= 0).sum())


def realign(
    centres: np.ndarray,
    offsets: np.ndarray,
    angles: np.ndarray,
    threshold: float,
    drift: Drift | None,
    margin: int = 2,
) -> tuple[np.ndarray, int]:
    """Redraw the runs of points whose mismatch angle exceeds ``threshold`` [deg].

    Each run is widened by ``margin`` points on both sides first: the smoothing behind
    the angles spreads an error over its neighbours, and the apex of a kink, where the
    tangent turns back, can look aligned.

    A run is redrawn from the good point before it along the drift (straight where the
    drift is unknown), and the error left at the good point after it is spread linearly
    over the run; a run at an end of the line is drawn from its one good neighbour.
    Lines with no good point are left as they are.

    Returns
    -------
    centres, runs
        The new points (same offsets) and the number of runs redrawn.
    """
    out = np.array(centres, dtype=np.float64, copy=True)
    bad_all = np.asarray(angles, dtype=np.float64) > threshold
    runs = 0
    for i in range(len(offsets) - 1):
        a, b = offsets[i], offsets[i + 1]
        bad = bad_all[a:b]
        if margin > 0 and bad.any():
            bad = ndimage.binary_dilation(bad, iterations=int(margin))
        if not bad.any() or bad.all():
            continue
        p = out[a:b]
        edges = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(int), [0]])))
        for s, e in zip(edges[::2], edges[1::2], strict=True):  # run s ... e - 1
            runs += 1
            if s > 0:  # forward from the good point before
                q = p[s - 1, 1:].copy()
                for k in range(s, e):
                    steps = p[k, 0] - p[k - 1, 0]
                    q = q + _shift(drift, int(np.floor(p[k - 1, 0])), q[None], (0, 0))[0] * steps
                    p[k, 1:] = q
                if e < len(p):  # meet the good point after
                    steps = p[e, 0] - p[e - 1, 0]
                    end = q + _shift(drift, int(np.floor(p[e - 1, 0])), q[None], (0, 0))[0] * steps
                    err = p[e, 1:] - end
                    span = p[e, 0] - p[s - 1, 0]
                    for k in range(s, e):
                        p[k, 1:] += err * (p[k, 0] - p[s - 1, 0]) / span
            else:  # a run at the start: backwards from the good point after
                q = p[e, 1:].copy()
                for k in range(e - 1, s - 1, -1):
                    steps = p[k + 1, 0] - p[k, 0]
                    q = q - _shift(drift, int(np.floor(p[k + 1, 0])), q[None], (0, 0))[0] * steps
                    p[k, 1:] = q
    return out, runs


class _Occupied:
    """The line points of every slice, for keeping new points clear of them."""

    def __init__(self, lines: list[np.ndarray], n: int):
        self.by_slice: list[list[np.ndarray]] = [[] for _ in range(n)]
        for ln in lines:
            self.add(ln)

    def add(self, line: np.ndarray) -> None:
        for p in line:
            k = int(np.floor(p[0]))
            if 0 <= k < len(self.by_slice):
                self.by_slice[k].append(p[1:])

    def points(self, k: int) -> np.ndarray:
        return np.array(self.by_slice[k]).reshape(-1, 2)

    def clear(self, k: int, q: np.ndarray, min_distance: float) -> bool:
        pts = self.points(k)
        return pts.size == 0 or np.hypot(*(pts - q).T).min() >= min_distance


def _grow(binary, start_k, q0, direction, diameter, drift, occupied, min_distance, max_off):
    """Points of a fibre grown from ``q0`` at slice ``start_k`` (excluded) one slice at a
    time in ``direction``: along the drift, drawn to the fibre pixels within half a
    diameter, until it leaves the stack, comes within ``min_distance`` of another line or
    is off the fibre pixels for more than ``max_off`` slices. Returns ``{slice: point}``."""
    n, h, w = binary.shape
    out = {}
    q, off, k = np.asarray(q0, np.float64).copy(), 0, int(start_k)
    while True:
        step = _shift(drift, k, q[None], (0, 0))[0]  # from slice k to the next
        k += direction
        q = q + direction * step
        if not (0 <= k < n and 0 <= q[0] < h and 0 <= q[1] < w):
            break
        q = _recentre(binary[k], q, diameter / 2.0)
        if not occupied.clear(k, q, min_distance):
            break
        off = 0 if binary[k, int(q[0]), int(q[1])] else off + 1
        if off > max_off:
            break
        out[k] = q.copy()
    grown = sorted(out, reverse=direction < 0)  # in the order grown
    while grown and not binary[grown[-1]][tuple(out[grown[-1]].astype(int))]:
        del out[grown.pop()]  # a tail that ran off the fibre pixels
    return out


def extend(
    binary: np.ndarray,
    centres: np.ndarray,
    offsets: np.ndarray,
    diameter: float,
    drift: Drift | None = None,
    min_distance: float | None = None,
    max_off: int = 3,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Grow every line beyond its ends, for fibres known to be continuous.

    A line starting after the first slice is grown backwards from its first point, one
    ending before the last slice forwards from its last point, as in :func:`fill`:
    along the drift, drawn to the fibre pixels, until it leaves the stack, meets another
    line (within ``min_distance``, default ``0.6 diameter``) or runs off the fibre pixels.
    Lines that now meet end to start can be joined with :func:`bridge`.

    Returns
    -------
    centres, offsets, slices
        The lines and the number of points added.
    """
    binary = np.asarray(binary, dtype=bool)
    n = binary.shape[0]
    min_distance = float(0.6 * diameter if min_distance is None else min_distance)
    lines = _lines(np.asarray(centres, dtype=np.float64), offsets)
    occupied = _Occupied(lines, n)
    added = 0
    out = []
    for ln in lines:
        k_first, k_last = int(np.floor(ln[0, 0])), int(np.floor(ln[-1, 0]))
        back = fwd = {}
        if k_first > 0:
            back = _grow(binary, k_first, ln[0, 1:], -1, diameter, drift, occupied,
                         min_distance, max_off)  # fmt: skip
        if k_last < n - 1:
            fwd = _grow(binary, k_last, ln[-1, 1:], 1, diameter, drift, occupied,
                        min_distance, max_off)  # fmt: skip
        new = [np.array([[k + 0.5, *back[k]] for k in sorted(back)]).reshape(-1, 3), ln,
               np.array([[k + 0.5, *fwd[k]] for k in sorted(fwd)]).reshape(-1, 3)]  # fmt: skip
        grown = np.vstack(new)
        occupied.add(new[0])
        occupied.add(new[2])
        added += len(back) + len(fwd)
        out.append(grown)
    c, o = _pack(out)
    return c, o, added


def fill(
    binary: np.ndarray,
    centres: np.ndarray,
    offsets: np.ndarray,
    diameter: float,
    drift: Drift | None = None,
    window: float | None = None,
    deficit: float | None = 0.1,
    min_distance: float | None = None,
    seed_every: int = 20,
    max_off: int = 3,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Add fibres where the lines account for too little of the fibre volume fraction.

    Parameters
    ----------
    binary
        ``(n, H, W)`` fibre pixels of the stack (a segmentation).
    centres, offsets
        The lines so far.
    diameter
        Nominal fibre diameter [pixels].
    drift
        Shift per slice for growing the new fibres (straight where it is unknown).
    window
        Side of the square window of the volume fractions [pixels]; default 3 diameters.
    deficit
        Smallest deficit of volume fraction (segmentation minus lines) to seed in; None
        seeds at every object centre (maximum of the distance to the background) that no
        line passes within ``min_distance`` of, e.g. with fibre cores as ``binary``.
    min_distance
        Smallest distance from a new fibre to any line [pixels]; default ``diameter``.
    seed_every
        Seeds are placed in every ``seed_every``-th slice (and the last).
    max_off
        A growing fibre stops after this many consecutive slices off the fibre pixels.
    progress
        ``progress(done, total)`` after each seeding slice.

    Returns
    -------
    centres, offsets, added
        The lines with the new ones appended, and how many were added.
    """
    binary = np.asarray(binary, dtype=bool)
    n, h, w = binary.shape
    window = 3.0 * diameter if window is None else window
    min_distance = float(diameter if min_distance is None else min_distance)
    lines = _lines(np.asarray(centres, dtype=np.float64), offsets)
    occupied = _Occupied(lines, n)
    added: list[np.ndarray] = []
    seeds = sorted(set(range(0, n, max(1, seed_every))) | {n - 1})
    yy, xx = np.mgrid[:h, :w] + 0.5
    for done, ks in enumerate(seeds, start=1):
        depth = ndimage.distance_transform_edt(binary[ks])
        size = max(3, int(round(diameter / 2.0)) | 1)
        candidate = (depth > 0) & (depth == ndimage.maximum_filter(depth, size=size))
        if deficit is None:
            need = depth  # every uncovered centre, the deepest first
        else:
            pts = occupied.points(ks)
            need = local_vf(binary[ks], window) - tracks_vf(pts, (h, w), diameter, window)
            candidate &= need > deficit
        pts = occupied.points(ks)
        if pts.size:
            near = cKDTree(pts).query(np.column_stack([yy[candidate], xx[candidate]]))[0]
            keep = np.zeros_like(candidate)
            keep[candidate] = near >= min_distance
            candidate = keep
        order = np.argsort(-need[candidate], kind="stable")
        rows, cols = yy[candidate][order], xx[candidate][order]
        for r0, c0 in zip(rows, cols, strict=True):
            q0 = np.array([r0, c0])
            if not occupied.clear(ks, q0, min_distance):
                continue
            line = {ks: q0}
            for direction in (1, -1):  # grow forwards, then backwards
                line.update(_grow(binary, ks, q0, direction, diameter, drift, occupied,
                                  min_distance, max_off))  # fmt: skip
            pts_line = np.array([[k + 0.5, *line[k]] for k in sorted(line)])
            if len(pts_line) < 2:
                continue
            occupied.add(pts_line)
            added.append(pts_line)
        if progress is not None:
            progress(done, len(seeds))
    c, o = _pack(lines + added)
    return c, o, len(added)


def _bernstein(t: np.ndarray, degree: int) -> np.ndarray:
    """Bernstein basis ``(len(t), degree + 1)`` at parameters ``t`` in [0, 1]."""
    from math import comb

    t = np.asarray(t, dtype=np.float64)[:, None]
    i = np.arange(degree + 1)[None, :]
    coef = np.array([comb(degree, j) for j in range(degree + 1)], np.float64)[None, :]
    return coef * t**i * (1.0 - t) ** (degree - i)


def fit_bezier(
    centres: np.ndarray, offsets: np.ndarray, n_control: int = 10, stiffness: float = 0.01
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Fit each line with a Bézier curve along the slices.

    Each line's ``(row, column)`` is fitted, by least squares, as a Bézier curve of
    ``n_control`` control points in the parameter ``t``, the slice position from its first
    (``t = 0``) to its last slice (``t = 1``): a curve that is a function of the slice, as
    a fibre crossing the slices is. The bend of the control polygon (second differences of
    the control points) is penalised by ``stiffness`` times the number of points: the ends
    of a high-degree fit, held by few points, would otherwise follow the noise. Lines with
    few points get fewer control points (a third of their points, at least two: a
    straight line). The curve is then sampled at
    every slice the line spans, gaps included.

    Parameters
    ----------
    centres, offsets
        The lines (:attr:`~inspection.plugin.ud_fiber_track.tracking.Fibres.centres`).
    n_control
        Control points per line, >= 2 (2: straight lines).
    stiffness
        Weight of the bend penalty (0: plain least squares). 0.01 halves the error at the
        ends of a noisy straight fibre and follows a gentle bend within a few hundredths
        of a pixel.

    Returns
    -------
    centres, offsets, controls
        The sampled curves (one point per slice) and the control points of each,
        ``(m, 3)`` ``(slice, row, column)``.
    """
    if n_control < 2:
        raise ValueError(f"n_control must be >= 2, got {n_control}")
    out, controls = [], []
    for ln in _lines(np.asarray(centres, dtype=np.float64), offsets):
        k0, k1 = ln[0, 0], ln[-1, 0]
        if len(ln) < 2 or k1 <= k0:
            out.append(ln.copy())
            controls.append(ln.copy())
            continue
        m = int(min(n_control, max(2, len(ln) // 3)))
        t = (ln[:, 0] - k0) / (k1 - k0)
        basis = _bernstein(t, m - 1)
        bend = np.diff(np.eye(m), 2, axis=0)
        normal = basis.T @ basis + stiffness * len(t) * (bend.T @ bend)
        ctrl = np.linalg.lstsq(normal, basis.T @ ln[:, 1:], rcond=None)[0]
        ks = np.arange(k0, k1 + 0.5, 1.0)
        curve = _bernstein((ks - k0) / (k1 - k0), m - 1) @ ctrl
        out.append(np.column_stack([ks, curve]))
        controls.append(np.column_stack([np.linspace(k0, k1, m), ctrl]))
    c, o = _pack(out)
    return c, o, controls


def remove_short(
    centres: np.ndarray,
    offsets: np.ndarray,
    min_length: int,
    shape: tuple[int, int, int] | None = None,
    margin: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop the lines spanning fewer than ``min_length`` slices.

    With ``shape`` ``(n, H, W)`` of the stack, a short line is kept when an end of it is
    at the boundary of the stack: within one slice of its first or last slice, or within
    ``margin`` pixels of its sides (a fibre cut by the boundary, not a fragment).

    Returns
    -------
    centres, offsets, removed
    """
    lines = _lines(np.asarray(centres, dtype=np.float64), offsets)

    def at_boundary(p) -> bool:
        if shape is None:
            return False
        n, h, w = shape
        side = min(p[1], h - p[1], p[2], w - p[2]) <= margin
        return side or p[0] < 1.5 or p[0] > n - 1.5

    keep = [
        ln
        for ln in lines
        if ln[-1, 0] - ln[0, 0] + 1 >= min_length or at_boundary(ln[0]) or at_boundary(ln[-1])
    ]
    c, o = _pack(keep)
    return c, o, len(lines) - len(keep)


def _slope(line: np.ndarray, at_end: bool, n: int = 5) -> np.ndarray:
    """Shift per slice ``(d_row, d_col)`` of a line near one end: a straight fit to its
    last (or first) ``n`` points; zero for a single point."""
    p = line[-n:] if at_end else line[:n]
    if len(p) < 2:
        return np.zeros(2)
    k = p[:, 0] - p[:, 0].mean()
    return (k[:, None] * (p[:, 1:] - p[:, 1:].mean(axis=0))).sum(axis=0) / (k * k).sum()


def common_slope(centres: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """The median shift per slice ``(d_row, d_col)`` of the lines, end to end: the fibres'
    common direction (robust to a few wild lines)."""
    first, last = centres[offsets[:-1]], centres[offsets[1:] - 1]
    span = last[:, 0] - first[:, 0]
    ok = span >= 1.0
    if not ok.any():
        return np.zeros(2)
    return np.median((last[ok, 1:] - first[ok, 1:]) / span[ok, None], axis=0)


def _hermite(p0, t0, p1, t1, k0: float, k1: float) -> np.ndarray:
    """Points at the slices strictly between ``k0`` and ``k1`` (slice coordinates) of the
    cubic from ``p0`` (slope ``t0`` per slice) to ``p1`` (slope ``t1``)."""
    ks = np.arange(k0 + 1.0, k1 - 0.5, 1.0)
    span = k1 - k0
    s = ((ks - k0) / span)[:, None]
    h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
    h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
    rc = h00 * p0 + h10 * span * t0 + h01 * p1 + h11 * span * t1
    return np.column_stack([ks, rc])


def close_ends(
    centres: np.ndarray,
    offsets: np.ndarray,
    shape: tuple[int, int, int],
    diameter: float,
    drift: Drift | None = None,
    max_distance: float | None = None,
    max_angle: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Close every end inside the stack, for fibres known to run through it.

    An end is *inside* when it is more than one slice from the first and last slices and
    more than half a diameter from the sides. First, a line ending inside is joined to a
    line starting inside after it, however many slices apart: candidates are the starts
    within ``max_distance`` (default ``0.5 diameter``) plus ``tan(max_angle)`` per slice
    of the gap of where the end was heading (along the drift, else the fibres' common
    direction, :func:`common_slope`), taken one to one, the nearest first; the gap is
    filled by a cubic meeting both lines, their slopes held within ``max_angle`` of the
    common direction. Then every end still inside is carried on to the first or last
    slice (or a side) in the same way, stopping short of another line
    (``0.6 diameter``).

    Every point added is *inferred*: no cross-section supports it.

    Returns
    -------
    centres, offsets, inferred, joins, extended
        The lines; per point, whether it was inferred; the number of joins, and of ends
        carried on.
    """
    centres = np.asarray(centres, dtype=np.float64)
    n, h, w = shape
    margin = diameter / 2.0
    max_distance = 0.5 * diameter if max_distance is None else float(max_distance)
    lines = _lines(centres, offsets)
    flags = [np.zeros(len(ln), bool) for ln in lines]
    common = common_slope(centres, offsets)
    tilt = np.tan(np.radians(max_angle))

    def held(slope: np.ndarray) -> np.ndarray:
        """A line's own slope, held within ``max_angle`` of the common direction."""
        dev = slope - common
        norm = np.hypot(*dev)
        return common + (dev if norm <= tilt else dev * (tilt / norm))

    def inside(p) -> bool:
        return 1.0 <= p[0] <= n - 1.0 and min(p[1], p[2], h - p[1], w - p[2]) > margin

    trails: dict[int, list[np.ndarray]] = {}  # per end, its positions slice by slice

    def heading(i: int, k_to: float) -> np.ndarray:
        """Where the end of line ``i`` goes by slice ``k_to``: stepped along the drift.
        The steps are kept, so every end is stepped once however many starts it meets."""
        k0 = lines[i][-1, 0]
        steps = max(0, int(np.ceil(k_to - 0.5 - k0)))
        trail = trails.setdefault(i, [lines[i][-1, 1:].copy()])
        while len(trail) <= steps:
            k = k0 + (len(trail) - 1)
            trail.append(trail[-1] + _shift(drift, int(np.floor(k)), trail[-1][None], common)[0])
        return trail[steps]

    # 1. joins: inside ends to later inside starts
    ends = [i for i, ln in enumerate(lines) if inside(ln[-1])]
    starts = [j for j, ln in enumerate(lines) if inside(ln[0])]
    cands = []
    for i in ends:
        for j in starts:
            gap = lines[j][0, 0] - lines[i][-1, 0]
            if j == i or gap < 1.0:
                continue
            d = np.hypot(*(heading(i, lines[j][0, 0]) - lines[j][0, 1:]))
            limit = max_distance + tilt * gap
            if d <= limit:
                cands.append((d / limit, i, j))
    nxt: dict[int, int] = {}
    prev: dict[int, int] = {}
    for _, i, j in sorted(cands):
        if i in nxt or j in prev:
            continue
        a = j  # no cycles: j's chain must not lead back to i
        while a in nxt:
            a = nxt[a]
        if a == i:
            continue
        nxt[i], prev[j] = j, i
    merged, merged_flags = [], []
    for i in range(len(lines)):
        if i in prev:
            continue
        parts, pflags, a = [lines[i]], [flags[i]], i
        while a in nxt:
            b = nxt[a]
            t0, t1 = held(_slope(lines[a], True)), held(_slope(lines[b], False))
            fill = _hermite(lines[a][-1, 1:], t0, lines[b][0, 1:], t1,
                            lines[a][-1, 0], lines[b][0, 0])  # fmt: skip
            parts += [fill, lines[b]]
            pflags += [np.ones(len(fill), bool), flags[b]]
            a = b
        merged.append(np.vstack(parts))
        merged_flags.append(np.concatenate(pflags))
    joins = len(nxt)

    # 2. carry the ends still inside on to the boundary
    occupied = _Occupied(merged, n)
    min_distance = 0.6 * diameter
    extended = 0
    for idx, ln in enumerate(merged):
        new_parts = {}
        for direction in (-1, 1):
            end = ln[0] if direction < 0 else ln[-1]
            if not inside(end):
                continue
            q, k = end[1:].copy(), int(np.floor(end[0]))
            pts = []
            while True:
                step = _shift(drift, k, q[None], common)[0]
                k += direction
                q = q + direction * step
                if not (0 <= k < n and 0 <= q[0] < h and 0 <= q[1] < w):
                    break
                if not occupied.clear(k, q, min_distance):
                    break
                pts.append([k + 0.5, *q])
            if pts:
                pts = np.array(pts)
                new_parts[direction] = pts[::-1] if direction < 0 else pts
                occupied.add(pts)
                extended += 1
        if new_parts:
            before = new_parts.get(-1, np.zeros((0, 3)))
            after = new_parts.get(1, np.zeros((0, 3)))
            merged[idx] = np.vstack([before, ln, after])
            merged_flags[idx] = np.concatenate(
                [np.ones(len(before), bool), merged_flags[idx], np.ones(len(after), bool)]
            )
    c, o = _pack(merged)
    inferred = np.concatenate(merged_flags) if merged_flags else np.zeros(0, bool)
    return c, o, inferred, joins, extended


def render(
    centres: np.ndarray, offsets: np.ndarray, shape: tuple[int, int, int], diameter: float
) -> np.ndarray:
    """Lines drawn as disks of ``diameter`` in each slice they cross: ``int32`` labels,
    line ``i`` as ``i + 1`` (a later line overwrites an earlier one where they overlap)."""
    n, h, w = shape
    out = np.zeros(shape, np.int32)
    rad = diameter / 2.0
    for i, ln in enumerate(_lines(np.asarray(centres, dtype=np.float64), offsets)):
        for k0, r, c in ln:
            k = int(np.floor(k0))
            if not 0 <= k < n:
                continue
            r0, r1 = max(0, int(r - rad)), min(h, int(r + rad) + 1)
            c0, c1 = max(0, int(c - rad)), min(w, int(c + rad) + 1)
            if r0 >= r1 or c0 >= c1:
                continue
            rr = np.arange(r0, r1)[:, None] + 0.5 - r
            cc = np.arange(c0, c1)[None, :] + 0.5 - c
            out[k, r0:r1, c0:c1][rr * rr + cc * cc <= rad * rad] = i + 1
    return out
