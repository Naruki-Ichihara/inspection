"""UD fibres in 3D from their cross-sections, by linking centroids from slice to slice.

The input is a stack of slices normal to the fibres, ``(n, H, W)``: the z slices of a
unidirectional composite whose fibres run along z, holding the fibre cross-sections as
separate objects, e.g. from :func:`inspection.segmentation.split_stack`. Slice by slice,
every fibre still open predicts where its centre will be, and the cross-sections of the
slice are linked to the fibres by the distance between their centroid and that
prediction:

* **prediction**: from the fibre's own motion (its centroid shift per slice, smoothed over
  the slices it has crossed), or from a *drift* such as the fibre direction of an
  orientation analysis (:func:`drift_from_angles`) where it is known;
* **linking**: pairs closer than ``max_shift`` (times the square root of the slices since
  the fibre was last seen) are taken in order of increasing cost, one to one; the cost is
  the distance plus ``max_shift`` for every slice skipped, so continuing a fibre beats
  reviving one that has paused;
* **merges**: where the predicted centres of two or more fibres seen in the previous
  slice fall inside one cross-section at least 1.4 times the median cross-section of the
  slice (touching fibres the 2D split has left as one object), its pixels are divided
  among those fibres, each pixel going to the nearest predicted centre, before linking;
* **small cross-sections** (fewer than ``min_area`` pixels) are ignored;
* **gaps**: a fibre left without a cross-section stays open for ``max_gap`` slices, so a
  cross-section missing in a few slices does not break it; after that it ends. A
  cross-section left unlinked starts a new fibre.

So a fibre never branches, and discontinuous fibres (ends farther apart than the gap)
come out as separate fibres. A fibre has at most one cross-section per slice; their
centroids in slice order are its centre line (:meth:`Fibres.centerline`). Coordinates are
continuous, in voxels of the stack ``(slice, row, column)``: voxel ``j`` spans
``[j, j + 1)``.

Examples
--------
>>> import numpy as np
>>> from inspection.plugin.ud_fiber_track.tracking import track
>>> objects = np.zeros((6, 8, 8), np.int32)
>>> objects[:, 1:3, 1:3] = 1            # one fibre through every slice
>>> objects[3, 1:3, 1:3] = 0            # ... missing in slice 3: bridged
>>> objects[:2, 5:7, 5:7] = 2           # another, ending after slice 1
>>> f = track(objects, max_gap=1)
>>> f.count, f.start.tolist(), f.stop.tolist(), f.gaps.tolist()
(2, [0, 0], [6, 2], [1, 0])
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numba
import numpy as np
from scipy.spatial import cKDTree

__all__ = [
    "Drift",
    "Fibres",
    "drift_from_angles",
    "smooth_centres",
    "track",
]

Drift = Callable[[int, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
"""``drift(k, rows, cols) -> (d_rows, d_cols)``: the shift per slice of fibres at these
centroids of slice ``k``; NaN where unknown (the fibre's own motion is used there)."""

_SMOOTHING = 0.3  # weight of the latest shift in a fibre's smoothed motion


@dataclass(frozen=True, eq=False)
class Fibres:
    """Tracked fibres; fibre ``i`` has label ``i + 1``."""

    labels: np.ndarray
    """``int32`` fibre labels of the stack, ``(n, H, W)``; 0 in the background."""
    start: np.ndarray
    """First slice of each fibre."""
    stop: np.ndarray
    """One past its last slice."""
    gaps: np.ndarray
    """Slices skipped inside each fibre (no cross-section there)."""
    voxels: np.ndarray
    """Number of voxels of each fibre."""
    centres: np.ndarray
    """``(P, 3)`` centroids ``(slice, row, column)`` of every cross-section, fibre by
    fibre, each fibre in slice order."""
    offsets: np.ndarray
    """``(count + 1,)``: the centroids of fibre ``i`` are
    ``centres[offsets[i]:offsets[i + 1]]``."""
    max_shift: float
    max_gap: int

    @property
    def count(self) -> int:
        return int(self.start.size)

    @property
    def length(self) -> np.ndarray:
        """Number of slices each fibre spans (gaps included)."""
        return self.stop - self.start

    def centerline(self, i: int) -> np.ndarray:
        """The centre line of fibre ``i`` (label ``i + 1``): its centroids, slice by slice."""
        return self.centres[self.offsets[i] : self.offsets[i + 1]]

    def filtered(self, min_length: int, keep_ends: bool = False) -> Fibres:
        """The fibres spanning at least ``min_length`` slices, relabelled ``1 ... count``;
        the voxels of the others become background.

        ``keep_ends`` keeps every fibre touching the first or the last slice of the stack
        (it may continue beyond it), e.g. for a preview of a few slices.
        """
        n = self.labels.shape[0]
        keep = self.length >= min_length
        if keep_ends:
            keep |= (self.start == 0) | (self.stop == n)
        new = np.zeros(self.count + 1, np.int32)
        new[1:][keep] = np.arange(1, int(keep.sum()) + 1, dtype=np.int32)
        sizes = np.diff(self.offsets)
        points = np.repeat(keep, sizes)
        kept_sizes = sizes[keep]
        return replace(
            self,
            labels=new[self.labels],
            start=self.start[keep],
            stop=self.stop[keep],
            gaps=self.gaps[keep],
            voxels=self.voxels[keep],
            centres=self.centres[points],
            offsets=np.concatenate([[0], np.cumsum(kept_sizes)]).astype(np.int64),
        )


@numba.njit(cache=True)
def _smooth(centres, offsets, sigma, out):
    reach = 3.0 * sigma
    for f in range(offsets.size - 1):
        a, b = offsets[f], offsets[f + 1]
        lo = a
        for i in range(a, b):
            ki = centres[i, 0]
            while centres[lo, 0] < ki - reach:
                lo += 1
            s0 = s1 = s2 = 0.0
            t0 = np.zeros(2)
            t1 = np.zeros(2)
            j = lo
            while j < b and centres[j, 0] <= ki + reach:
                d = centres[j, 0] - ki
                w = np.exp(-0.5 * (d / sigma) ** 2)
                s0 += w
                s1 += w * d
                s2 += w * d * d
                for c in range(2):
                    t0[c] += w * centres[j, c + 1]
                    t1[c] += w * d * centres[j, c + 1]
                j += 1
            det = s0 * s2 - s1 * s1
            for c in range(2):
                if det > 1e-9 * s0 * s0:  # a line through the neighbours, at ki
                    out[i, c + 1] = (s2 * t0[c] - s1 * t1[c]) / det
                else:  # a single point in reach
                    out[i, c + 1] = t0[c] / s0


def smooth_centres(centres: np.ndarray, offsets: np.ndarray, sigma: float) -> np.ndarray:
    """Centre lines smoothed along the slices.

    Each centroid is replaced by the value at its slice of a straight line fitted to the
    centroids of the same fibre with Gaussian weights ``exp(-dk^2 / 2 sigma^2)`` on the
    slice distance ``dk`` (a local linear fit, within 3 sigma). Unlike a moving average, a
    straight fibre stays straight up to its ends, and slices skipped in a gap are weighted
    by their real distance. The slice coordinate is kept.

    Parameters
    ----------
    centres, offsets
        As :attr:`Fibres.centres` and :attr:`Fibres.offsets` (each fibre in slice order).
    sigma
        Width of the weights [slices]; 0 returns a copy unchanged.

    Returns
    -------
    numpy.ndarray
        ``(P, 3)`` smoothed centroids.
    """
    centres = np.ascontiguousarray(centres, dtype=np.float64)
    offsets = np.ascontiguousarray(offsets, dtype=np.int64)
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    out = centres.copy()
    if sigma > 0 and centres.shape[0]:
        _smooth(centres, offsets, float(sigma), out)
    return out


def drift_from_angles(
    theta: np.ndarray,
    phi: np.ndarray,
    axis: int = 0,
    offset: tuple[int, int, int] = (0, 0, 0),
) -> Drift:
    """A drift from orientation maps (:func:`inspection.orientation.polar_azimuth`).

    Parameters
    ----------
    theta, phi
        Polar and azimuthal angle maps [deg], ``(z, y, x)`` order, NaN where unknown.
    axis
        The array axis the stack is sliced along (the fibres' axis).
    offset
        Position of the stack's first voxel in the maps' voxels, ``(z, y, x)``: a stack
        voxel ``(k, r, c)`` is the map voxel with ``k`` along ``axis`` and ``(r, c)``
        along the two others (in order), plus ``offset``.

    Returns
    -------
    Drift
        The shift per slice ``(v_u / v_a, v_w / v_a)`` of the direction at the nearest map
        voxel, NaN outside the maps or where the fibre is nearly in the slice plane
        (``|v_a| < 0.2``).
    """
    u, w = (a for a in range(3) if a != axis)
    shape = np.asarray(theta.shape)

    def drift(k: int, rows: np.ndarray, cols: np.ndarray):
        idx = np.empty((3, rows.size), np.int64)
        idx[axis] = k + offset[axis]
        idx[u] = np.floor(rows).astype(np.int64) + offset[u]
        idx[w] = np.floor(cols).astype(np.int64) + offset[w]
        inside = ((idx >= 0) & (idx < shape[:, None])).all(axis=0)
        du = np.full(rows.size, np.nan)
        dw = np.full(rows.size, np.nan)
        if inside.any():
            at = tuple(idx[:, inside])
            t, p = np.radians(theta[at].astype(np.float64)), np.radians(phi[at].astype(np.float64))
            s = np.sin(t)
            v = np.stack([np.cos(t), s * np.sin(p), s * np.cos(p)])  # (z, y, x)
            va = v[axis]
            ok = np.abs(va) >= 0.2
            with np.errstate(invalid="ignore", divide="ignore"):
                du[inside] = np.where(ok, v[u] / va, np.nan)
                dw[inside] = np.where(ok, v[w] / va, np.nan)
        return du, dw

    return drift


@numba.njit(cache=True)
def _match(fibre, obj, cost, n_fibres, n_objects):
    """One-to-one links by increasing cost: ``link[j]`` is the fibre of object ``j``, -1."""
    link = np.full(n_objects, -1, np.int64)
    taken = np.zeros(n_fibres, np.bool_)
    order = np.argsort(cost, kind="mergesort")
    for i in order:
        f, j = fibre[i], obj[i]
        if taken[f] or link[j] >= 0:
            continue
        taken[f] = True
        link[j] = f
    return link


_MERGED = 1.4  # an object this many times the median cross-section may be merged


def _divide_merged(local: np.ndarray, m: int, predicted: np.ndarray) -> int:
    """Divide every object holding two or more predicted centres among them (in place).

    Only objects at least ``_MERGED`` times the median cross-section of the slice are
    divided (two fibres left as one); a cross-section of normal size holding two
    predictions keeps its single fibre. Each pixel goes to the nearest predicted centre;
    the first part keeps the object's label, the others get new labels after ``m``.
    Returns the new number of objects.
    """
    h, w = local.shape
    area = np.bincount(local.ravel(), minlength=m + 1)
    big = area >= _MERGED * np.median(area[1:]) if m else np.zeros(m + 1, bool)
    big[0] = False
    r = np.floor(predicted[:, 0]).astype(np.int64)
    c = np.floor(predicted[:, 1]).astype(np.int64)
    inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    holder = np.zeros(predicted.shape[0], np.int64)
    holder[inside] = local[r[inside], c[inside]]
    counts = np.bincount(holder, minlength=m + 1)
    counts[0] = 0
    for j in np.flatnonzero((counts >= 2) & big):
        centres = predicted[holder == j]
        pix = np.flatnonzero(local.ravel() == j)
        pr, pc = pix // w + 0.5, pix % w + 0.5
        d = (pr[:, None] - centres[:, 0]) ** 2 + (pc[:, None] - centres[:, 1]) ** 2
        part = np.argmin(d, axis=1)
        new = np.concatenate([[j], m + 1 + np.arange(centres.shape[0] - 1)])
        local.ravel()[pix] = new[part]
        m += centres.shape[0] - 1
    return m


def _compact(labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Objects of one slice renumbered ``1 ... m`` (any input numbering)."""
    values, inverse = np.unique(labels, return_inverse=True)
    local = inverse.reshape(labels.shape).astype(np.int64)
    if values[0] != 0:  # no background in this slice
        local += 1
    return local, int(values.size - (values[0] == 0))


class _Grow:
    """Per-fibre arrays that grow as fibres are added."""

    def __init__(self, **dtypes):
        self._a = {k: np.zeros((256,) + ((2,) if k in ("pos", "vel") else ()), d)
                   for k, d in dtypes.items()}  # fmt: skip
        self.n = 0

    def add(self, m: int) -> np.ndarray:
        while self.n + m > next(iter(self._a.values())).shape[0]:
            self._a = {k: np.concatenate([a, np.zeros_like(a)]) for k, a in self._a.items()}
        ids = np.arange(self.n, self.n + m)
        self.n += m
        return ids

    def __getattr__(self, name):
        return self.__dict__["_a"][name]


def track(
    objects: np.ndarray,
    max_shift: float = 3.0,
    max_gap: int = 3,
    drift: Drift | None = None,
    progress: Callable[[int, int], None] | None = None,
    min_area: int = 0,
) -> Fibres:
    """Link the cross-sections of consecutive slices into fibres.

    Parameters
    ----------
    objects
        ``(n, H, W)`` integer labels, 0 in the background, the objects of each slice
        distinct (their numbering may restart in every slice or run over the stack).
    max_shift
        Largest distance [pixels] between a fibre's predicted centre and a cross-section
        it is linked to, for consecutive slices (times ``sqrt(slices since seen)`` across
        a gap); about half a fibre radius to a radius.
    max_gap
        Slices a fibre may skip (no cross-section linked) and still continue; 0 ends a
        fibre at its first missing slice.
    drift
        Optional prediction of the shift per slice (:data:`Drift`), e.g.
        :func:`drift_from_angles`; the fibre's own motion is used where it is NaN.
    min_area
        Cross-sections of fewer pixels are ignored (left as background), e.g. specks of
        noise; 0 keeps them all.
    progress
        Called as ``progress(done, total)`` after each slice; an exception raised in it
        stops the run.

    Returns
    -------
    Fibres
    """
    objects = np.asarray(objects)
    if objects.ndim != 3:
        raise ValueError(f"objects must be (n, H, W), got shape {objects.shape}")
    if not np.issubdtype(objects.dtype, np.integer):
        raise ValueError(f"objects must be integer labels, got {objects.dtype}")
    if not max_shift > 0:
        raise ValueError(f"max_shift must be positive, got {max_shift}")
    if max_gap < 0:
        raise ValueError(f"max_gap must be >= 0, got {max_gap}")
    n, h, w = objects.shape
    out = np.zeros(objects.shape, np.int32)
    rows = np.repeat(np.arange(h, dtype=np.float64) + 0.5, w)  # voxel centres, flattened
    cols = np.tile(np.arange(w, dtype=np.float64) + 0.5, h)
    fib = _Grow(
        start=np.int64, last=np.int64, seen=np.int64, voxels=np.int64,
        pos=np.float64, vel=np.float64,
    )  # fmt: skip
    found: list[tuple[np.ndarray, int, np.ndarray, np.ndarray]] = []  # per slice
    for k in range(n):
        local, m = _compact(objects[k])
        if min_area > 1 and m:
            small = np.bincount(local.ravel(), minlength=m + 1) < min_area
            small[0] = False
            if small.any():
                local[small[local]] = 0
                local, m = _compact(local)
        open_ = np.flatnonzero(k - fib.last[: fib.n] - 1 <= max_gap) if fib.n else np.empty(0)
        if open_.size:
            steps = (k - fib.last[open_]).astype(np.float64)
            shift = fib.vel[open_].copy()
            if drift is not None:
                du, dw = drift(k, fib.pos[open_, 0], fib.pos[open_, 1])
                known = np.isfinite(du) & np.isfinite(dw)
                shift[known] = np.column_stack([du, dw])[known]
            predicted = fib.pos[open_] + shift * steps[:, None]
            just_seen = steps == 1  # fibres in a gap do not divide a cross-section
            if m and _divide_merged(local, m, predicted[just_seen]) > m:
                local, m = _compact(local)  # renumber: a part may have got no pixel
        area = np.bincount(local.ravel(), minlength=m + 1)
        if m:
            flat = local.ravel()
            cr = np.bincount(flat, weights=rows, minlength=m + 1)[1:] / area[1:]
            cc = np.bincount(flat, weights=cols, minlength=m + 1)[1:] / area[1:]
        link = np.full(m, -1, np.int64)
        if m and open_.size:
            radius = max_shift * np.sqrt(steps)
            near = cKDTree(np.column_stack([cr, cc])).query_ball_point(predicted, radius)
            counts = np.fromiter((len(a) for a in near), np.int64, open_.size)
            if counts.sum():
                pf = np.repeat(np.arange(open_.size), counts)
                pj = np.concatenate([np.asarray(a, np.int64) for a in near if a])
                d = np.hypot(cr[pj] - predicted[pf, 0], cc[pj] - predicted[pf, 1])
                cost = d + max_shift * (steps[pf] - 1.0)
                local_link = _match(pf, pj, cost, open_.size, m)
                linked = local_link >= 0
                link[linked] = open_[local_link[linked]]
        # update the linked fibres
        j = np.flatnonzero(link >= 0)
        if j.size:
            f = link[j]
            steps = (k - fib.last[f]).astype(np.float64)
            new_pos = np.column_stack([cr[j], cc[j]])
            step = (new_pos - fib.pos[f]) / steps[:, None]
            first = fib.seen[f] == 1
            vel = np.where(first[:, None], step, (1 - _SMOOTHING) * fib.vel[f] + _SMOOTHING * step)
            norm = np.hypot(vel[:, 0], vel[:, 1])
            vel *= np.minimum(1.0, max_shift / np.maximum(norm, 1e-12))[:, None]
            fib.vel[f] = vel
            fib.pos[f] = new_pos
            fib.last[f] = k
            fib.seen[f] += 1
            fib.voxels[f] += area[j + 1]
        # start new fibres
        new = np.flatnonzero(link < 0)
        if new.size:
            ids = fib.add(new.size)
            link[new] = ids
            fib.start[ids] = k
            fib.last[ids] = k
            fib.seen[ids] = 1
            fib.voxels[ids] = area[new + 1]
            fib.pos[ids] = np.column_stack([cr[new], cc[new]])
            fib.vel[ids] = 0.0
        if m:
            label = np.concatenate([[0], link + 1])
            out[k] = label[local]
            found.append((link + 1, k, cr, cc))
        if progress is not None:
            progress(k + 1, n)
    count = fib.n
    if found:
        ids = np.concatenate([f for f, _, _, _ in found])
        centres = np.column_stack(
            [
                np.concatenate([np.full(f.size, k + 0.5) for f, k, _, _ in found]),
                np.concatenate([r for _, _, r, _ in found]),
                np.concatenate([c for _, _, _, c in found]),
            ]
        )
        order = np.lexsort((centres[:, 0], ids))  # by fibre, then by slice
        centres = centres[order]
        sizes = np.bincount(ids - 1, minlength=count)
    else:
        centres, sizes = np.zeros((0, 3)), np.zeros(count, np.int64)
    start = fib.start[:count].copy()
    stop = fib.last[:count] + 1
    return Fibres(
        labels=out,
        start=start,
        stop=stop,
        gaps=(stop - start) - fib.seen[:count],
        voxels=fib.voxels[:count].copy(),
        centres=centres,
        offsets=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
        max_shift=float(max_shift),
        max_gap=int(max_gap),
    )
