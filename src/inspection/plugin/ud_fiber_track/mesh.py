"""A finite-element mesh of UD fibres and matrix, from the fibres' centre lines (gmsh).

Each fibre becomes a solid lofted through circles of its diameter centred on its centre
line every few slices (OpenCASCADE, through gmsh); the solids and the box of the region
are fragmented together, so fibres and matrix share their interfaces, and the whole is
meshed with tetrahedra (gmsh). Before that:

* **fibres closer** than ``d + gap`` anywhere (gmsh cannot mesh surfaces that touch) are
  either moved apart, keeping their diameter (``resolve="shift"``, the default), or shrunk
  (``"shrink"``) down to ``min_diameter`` (80 % of the diameter); of two lines that would
  need more, the one straying furthest from the common direction is dropped;
* a fibre that would graze a side of the region (OpenCASCADE cannot cut a surface that
  grazes a plane) is settled: it is decided once whether it crosses that side, and it is
  moved where needed to cross it, or stay clear of it, by a tenth of a diameter all along
  (:func:`_settle_at_sides`); the radius is kept.

Lines that do not span every slice are continued from their ends along the fibres' common
direction; fibres cut by the sides are clipped there.

The result (:class:`FeMesh`) is a tetrahedral mesh, linear (``TET4``) or quadratic
(``TET10``, the node order of VTK and meshio): ``points (N, 3)`` and ``cells (M, 4 | 10)``,
with per-element arrays for the material (0 matrix, 1 fibre), the fibre number and the
fibre direction. It loads directly into FEAX as ``feax.Mesh(points, cells, ele_type)``;
the material and direction are per-cell arrays in the order of ``cells``. Coordinates are
physical: voxel indices of the volume ``(x, y, z) = (column, row, slice)`` times the voxel
spacing.

Needs gmsh (``pip install gmsh``; GPL).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .modify import common_slope

__all__ = ["FeMesh", "fibre_mesh"]
_COUPLING = 30  # most rounds matching the sections to the points between them
_COUPLING_TOL = 1e-3  # ... until they match to this fraction of the separation
_COUPLING_STALL = 3  # ... or this many rounds have not improved the match by 10 %
_SEPARATE_CHECK = 100  # pushing apart stops if this many pushes cut the shortfall < 1 %
_THIN_STEP = 0.01  # a jam is thinned by this fraction of the fibres a round (at least one)
_THIN_MAX = 0.05  # ... and by at most this fraction in all
_DOUBLED = 0.5  # periodic: a fibre whose copy across a side comes closer than this
# fraction of the diameter to another fibre (the copy's centre inside it) may be doubled

# gmsh's 10-node tetrahedron to VTK's (and meshio's, FEAX's): the last two edge nodes swap
_TET10_FROM_GMSH = [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]
# swapping corners 1 and 2 (to flip a tetrahedron) in VTK's 10-node order
_TET10_FLIP = [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]


@dataclass
class FeMesh:
    """A conforming tetrahedral mesh of fibres and matrix."""

    points: np.ndarray
    """``(N, 3)`` float64 node coordinates ``(x, y, z)``, physical units."""
    cells: np.ndarray
    """``(M, 4)`` (TET4) or ``(M, 10)`` (TET10) int32 node indices, positive volume."""
    material: np.ndarray
    """``(M,)`` int8: 0 matrix, 1 fibre."""
    fibre: np.ndarray
    """``(M,)`` int32: the fibre (index of its centre line in the input) of each element,
    -1 for the matrix."""
    direction: np.ndarray
    """``(M, 3)`` float32 unit fibre direction of fibre elements (0 for the matrix)."""
    info: dict = field(default_factory=dict)
    """What was built: counts, settings, the fibres dropped and shrunk, the quality."""
    ele_type: str = "TET4"
    periodic: np.ndarray | None = None
    """For a periodic mesh, ``(K, 3)`` int32 rows ``(master, slave, axis)``: node
    ``slave`` on the side ``x = x0`` (axis 0) or ``y = y0`` (axis 1) is node ``master`` on
    the opposite side translated by the period. None if not periodic."""

    @property
    def n_nodes(self) -> int:
        return len(self.points)

    @property
    def n_elements(self) -> int:
        return len(self.cells)

    def save(self, path: str | Path) -> Path:
        """Write a ``.npz`` with ``points``, ``cells``, ``ele_type``, ``material``,
        ``fibre``, ``direction`` and ``info`` (JSON)."""
        path = Path(path)
        if path.suffix.lower() != ".npz":
            path = path.with_suffix(".npz")
        np.savez_compressed(
            path,
            points=self.points,
            cells=self.cells,
            ele_type=np.array(self.ele_type),
            material=self.material,
            fibre=self.fibre,
            direction=self.direction,
            info=np.array(json.dumps(self.info)),
            **({} if self.periodic is None else {"periodic": self.periodic}),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> FeMesh:
        """Read a mesh written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as f:
            return cls(
                points=f["points"],
                cells=f["cells"],
                material=f["material"],
                fibre=f["fibre"],
                direction=f["direction"],
                info=json.loads(str(f["info"])),
                ele_type=str(f["ele_type"]),
                periodic=f["periodic"] if "periodic" in f.files else None,
            )

    def save_vtu(self, path: str | Path) -> Path:
        """Write a VTK unstructured grid (``.vtu``, e.g. for ParaView) with the material,
        fibre and direction as cell data. Needs PyVista."""
        import pyvista as pv

        path = Path(path)
        if path.suffix.lower() != ".vtu":
            path = path.with_suffix(".vtu")
        k = self.cells.shape[1]
        kind = pv.CellType.TETRA if k == 4 else pv.CellType.QUADRATIC_TETRA
        cells = np.column_stack([np.full(len(self.cells), k), self.cells]).ravel()
        grid = pv.UnstructuredGrid(cells, np.full(len(self.cells), kind, np.uint8), self.points)
        grid.cell_data["material"] = self.material
        grid.cell_data["fibre"] = self.fibre
        grid.cell_data["direction"] = self.direction
        grid.save(str(path))
        return path

    def section(
        self, z: float, axis: int = 2, among: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The cut of the mesh by the plane where coordinate ``axis`` (0 x, 1 y, 2 z) is
        ``z`` (physical): per element cut, its polygon ``(K, 4, 2)`` in the two other
        coordinates in order (``(x, y)`` for a z cut; a triangle has a NaN fourth corner),
        in order around it, and the material. ``among``: indices of the only elements to
        consider (e.g. those known to reach the plane)."""
        cells = self.cells[:, :4] if among is None else self.cells[among, :4]
        span = np.ptp(self.points[:, axis]) or 1.0
        # off any node, so every cut has 3-4 corners
        h_all = self.points[cells, axis] - (z + 1e-7 * span)
        cut = np.flatnonzero((h_all.min(axis=1) < 0) & (h_all.max(axis=1) > 0))
        plane = [a for a in range(3) if a != axis]
        p, h = self.points[cells[cut]][..., plane], h_all[cut]
        if among is not None:
            cut = np.asarray(among)[cut]
        out = np.full((len(cut), 6, 2), np.nan)
        for e, (i, j) in enumerate(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))):
            hi, hj = h[:, i], h[:, j]
            on = hi * hj < 0
            t = np.where(on, hi / np.where(on, hi - hj, 1.0), 0.0)
            pt = p[:, i, :2] + (p[:, j, :2] - p[:, i, :2]) * t[:, None]
            out[on, e] = pt[on]
        centre = np.nanmean(out, axis=1)
        angle = np.arctan2(out[..., 1] - centre[:, None, 1], out[..., 0] - centre[:, None, 0])
        angle = np.where(np.isnan(angle), np.inf, angle)
        order = np.argsort(angle, axis=1)
        out = np.take_along_axis(out, order[..., None], axis=1)[:, :4]
        return out, self.material[cut]


# --- centre lines ------------------------------------------------------------------------


def _lines_at(centres, offsets, z: np.ndarray) -> np.ndarray:
    """``(F, len(z), 2)`` ``(row, column)`` of every line at the slice coordinates ``z``,
    continued straight beyond its ends along the fibres' common direction (a short line's
    own slope is too noisy to follow far)."""
    common = common_slope(centres, offsets)
    out = np.empty((len(offsets) - 1, len(z), 2))
    for i in range(len(offsets) - 1):
        p = centres[offsets[i] : offsets[i + 1]]
        for a in (1, 2):
            v = np.interp(z, p[:, 0], p[:, a])
            for ref, sel in ((p[0], z < p[0, 0]), (p[-1], z > p[-1, 0])):
                v[sel] = ref[a] + common[a - 1] * (z[sel] - ref[0])
            out[i, :, a - 1] = v
    return out


def _radii(c: np.ndarray, diameter: float, gap: float, box=None):
    """Per fibre: the radius keeping ``gap`` of matrix to every other fibre in every
    section, and the pairs with their limit. ``c``: ``(F, L, 2)`` centres ``(row,
    column)``; with ``box`` ``(H, W)`` the distances are periodic."""
    r = np.full(c.shape[0], diameter / 2.0)
    all_pairs, all_limits = [], []
    period = None if box is None else np.asarray(box, float)
    for j in range(c.shape[1]):
        if period is None:
            tree = cKDTree(c[:, j])
        else:
            tree = cKDTree(np.mod(c[:, j], period) % period, boxsize=period)
        pairs = tree.query_pairs(diameter + gap, output_type="ndarray")
        if pairs.size == 0:
            continue
        delta = c[pairs[:, 0], j] - c[pairs[:, 1], j]
        if period is not None:
            delta -= period * np.round(delta / period)
        dist = np.hypot(*delta.T)
        limit = np.maximum(dist - gap, 0.0) / 2.0
        np.minimum.at(r, pairs[:, 0], limit)
        np.minimum.at(r, pairs[:, 1], limit)
        all_pairs.append(pairs)
        all_limits.append(limit)
    if not all_pairs:
        return r, np.zeros((0, 2), np.int64), np.zeros(0)
    return r, np.vstack(all_pairs), np.concatenate(all_limits)


def _stray(c: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Per line: how far it strays from the common direction (the largest distance of its
    points from a straight line along it, through its mean)."""
    common = np.median((c[:, -1] - c[:, 0]) / (z[-1] - z[0]), axis=0)
    resid = c - (c[:, :1] + common[None, None] * (z - z[0])[None, :, None])
    resid -= resid.mean(axis=1, keepdims=True)
    return np.hypot(resid[..., 0], resid[..., 1]).max(axis=1)


def _thinning(pairs: np.ndarray, stray: np.ndarray, count: int) -> np.ndarray:
    """Up to ``count`` lines to drop from a jam (``pairs`` still too close after
    shifting): the ones straying furthest from the common direction, no two of a pair, so
    the room they leave is spread over the jam."""
    out: list[int] = []
    taken: set[int] = set()
    involved = np.unique(pairs.ravel())
    for f in involved[np.argsort(-stray[involved], kind="stable")]:
        if f in taken:
            continue
        out.append(int(f))
        if len(out) == count:
            break
        taken.add(int(f))
        taken.update(pairs[pairs[:, 0] == f, 1].tolist())
        taken.update(pairs[pairs[:, 1] == f, 0].tolist())
    return np.array(out, int)


def _across_sides(c: np.ndarray, diameter: float, reach: float,
                  box) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Per line, over the sections: the summed overlap ``reach - distance`` with the lines
    closer than ``reach`` across a side of the periodic ``box`` (through a copy), and the
    least such distance (inf if none)."""
    period = np.asarray(box, float)
    score = np.zeros(c.shape[0])
    least = np.full(c.shape[0], np.inf)
    for j in range(c.shape[1]):
        tree = cKDTree(np.mod(c[:, j], period) % period, boxsize=period)
        pairs = tree.query_pairs(reach, output_type="ndarray")
        if pairs.size == 0:
            continue
        delta = c[pairs[:, 0], j] - c[pairs[:, 1], j]
        wrap = np.round(delta / period)
        across = np.any(wrap != 0, axis=1)
        if not across.any():
            continue
        pairs = pairs[across]
        dist = np.hypot(*(delta[across] - period * wrap[across]).T)
        over = np.maximum(reach - dist, 0.0)
        for k in (0, 1):
            np.add.at(score, pairs[:, k], over)
            np.minimum.at(least, pairs[:, k], dist)
    return score, least


def _doubled(c: np.ndarray, z: np.ndarray, shape: tuple[int, int, int], diameter: float,
             reach: float) -> np.ndarray:  # fmt: skip
    """Periodic: the lines to drop as doubled across the sides, before moving apart.

    A fibre near a side and one near the opposite side may be the same fibre seen twice,
    or two that cannot both fit across the seam: its copy lands on the other. The count
    the cell should hold is the number density of the fibres in its interior (centres at
    least a diameter from the sides, over the sections within the stack) times its area.
    While there are more lines than that, of those whose copy comes closer than
    ``_DOUBLED`` diameters to another line, the one overlapping most across the sides
    (summed over the sections, up to ``reach``) is dropped.
    """
    n, h, w = shape
    inner = (z >= 0) & (z <= n)
    p = c[:, inner]
    band = diameter
    if h <= 2 * band or w <= 2 * band or not inner.any():
        return np.zeros(0, int)
    inside = ((p[..., 0] >= band) & (p[..., 0] <= h - band)
              & (p[..., 1] >= band) & (p[..., 1] <= w - band))  # fmt: skip
    density = inside.sum(axis=0).mean() / ((h - 2 * band) * (w - 2 * band))
    target = int(round(density * h * w))
    keep = np.arange(c.shape[0])
    while len(keep) > target:
        score, least = _across_sides(p[keep], diameter, reach, (float(h), float(w)))
        score[least >= _DOUBLED * diameter] = -1.0
        if score.max() < 0:
            break
        keep = np.delete(keep, int(np.argmax(score)))
    return np.setdiff1d(np.arange(c.shape[0]), keep)


def _drop_conflicts(c: np.ndarray, z: np.ndarray, diameter: float, gap: float,
                    min_diameter: float, box=None) -> np.ndarray:  # fmt: skip
    """The lines kept: until no fibre must shrink below ``min_diameter``, in each conflict
    the line straying furthest from the common direction is dropped."""
    stray = _stray(c, z)
    keep = np.arange(c.shape[0])
    while True:
        _, pairs, limit = _radii(c[keep], diameter, gap, box)
        bad = pairs[limit < min_diameter / 2.0]
        if len(bad) == 0:
            return keep
        worst = np.unique(bad.ravel())
        keep = np.delete(keep, worst[np.argmax(stray[keep[worst]])])


def _dips(c: np.ndarray, z: np.ndarray, diameter: float, gap: float, box=None) -> np.ndarray:
    """The segments between sections where two fibres, following smooth curves through
    the sections (cubic splines, as the lofted surfaces do), come closer than
    ``diameter + gap``."""
    from scipy.interpolate import CubicSpline

    if len(z) < 3:
        return np.zeros(0, int)
    spline = CubicSpline(z, c, axis=1)
    period = None if box is None else np.asarray(box, float)
    bad = set()
    for k in range(len(z) - 1):
        for t in (0.25, 0.5, 0.75):
            p = spline(z[k] + t * (z[k + 1] - z[k]))
            if period is None:
                tree = cKDTree(p)
            else:
                tree = cKDTree(np.mod(p, period) % period, boxsize=period)
            if tree.query_pairs(diameter + gap):
                bad.add(k)
                break
    return np.array(sorted(bad), int)


def _pair_directions(c: np.ndarray, reach: float, period):
    """For every two fibres that come within ``reach`` somewhere: the direction from the
    second to the first, averaged over all sections. Separating along it never makes two
    fibres swap sides from one section to the next (passing through each other).

    Returns ``(keys, directions)``: the pairs ``(a, b)``, ``a < b``, as sorted keys
    ``a * F + b``, and their unit directions ``(K, 2)``.
    """
    n = c.shape[0]
    found = []
    for j in range(c.shape[1]):
        pj = c[:, j]
        tree = cKDTree(pj) if period is None else cKDTree(np.mod(pj, period) % period,
                                                          boxsize=period)  # fmt: skip
        pairs = tree.query_pairs(reach, output_type="ndarray")
        if pairs.size:
            found.append(pairs[:, 0].astype(np.int64) * n + pairs[:, 1])
    if not found:
        return np.zeros(0, np.int64), np.zeros((0, 2))
    keys = np.unique(np.concatenate(found))
    delta = c[keys // n] - c[keys % n]  # (K, Z, 2)
    if period is not None:
        delta -= period * np.round(delta / period)
    unit = delta / np.maximum(np.hypot(delta[..., 0], delta[..., 1]), 1e-9)[..., None]
    mean = unit.mean(axis=1)
    norm = np.hypot(mean[:, 0], mean[:, 1])
    directions = np.tile([1.0, 0.0], (len(keys), 1))
    ok = norm > 1e-6
    directions[ok] = mean[ok] / norm[ok, None]
    return keys, directions


def _separate(pos: np.ndarray, target: float, period, step: float, max_iter: int,
              directions: dict, project=None):  # fmt: skip
    """Move the points ``(F, 2)`` of one section apart until every two are ``target``
    apart: each round, every pair closer than that moves apart along its direction (from
    ``directions``, else the line joining them) until their separation along it is
    ``target``, each by half the shortfall (at most ``step``), the moves of all pairs
    summed and damped by half. ``directions``: :func:`_pair_directions`.

    It stops early when the pairs are jammed: when ``_SEPARATE_CHECK`` rounds have cut
    their total shortfall by less than 1 % (the points too dense to all be ``target``
    apart; what is left is dropped later). ``project(pos)``, if given, moves the points
    to where they must stay (:meth:`_Walls.project`) after each round. Returns the points
    and whether they are all apart."""
    pos = pos.copy()
    keys, known = directions
    n = len(pos)
    checked = np.inf  # the total shortfall at the last check
    for it in range(max_iter):
        if period is None:
            tree = cKDTree(pos)
        else:
            tree = cKDTree(np.mod(pos, period) % period, boxsize=period)
        pairs = tree.query_pairs(target, output_type="ndarray")
        if pairs.size == 0:
            return pos, True
        delta = pos[pairs[:, 0]] - pos[pairs[:, 1]]
        if period is not None:
            delta -= period * np.round(delta / period)
        dist = np.hypot(delta[:, 0], delta[:, 1])
        unit = np.tile([1.0, 0.0], (len(pairs), 1))  # coincident points: any direction
        apart = dist > 1e-9
        unit[apart] = delta[apart] / dist[apart, None]
        if len(keys):  # the pair's own direction, if it has one
            key = pairs[:, 0].astype(np.int64) * n + pairs[:, 1]
            i = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
            hit = keys[i] == key
            unit[hit] = known[i[hit]]
        along = (delta * unit).sum(axis=1)
        if it % _SEPARATE_CHECK == 0:
            short = float(np.maximum(target - dist, 0.0).sum())
            if short > 0.99 * checked:
                return pos, False  # jammed: not getting anywhere
            checked = short
        size = np.minimum(step, 0.5 * np.maximum(target - along, 0.0) + 1e-3)[:, None] * unit
        move = np.zeros_like(pos)
        np.add.at(move, pairs[:, 0], size)
        np.add.at(move, pairs[:, 1], -size)
        pos += 0.5 * move
        if project is not None:
            pos = project(pos)
    return pos, False


def _shift_apart(c: np.ndarray, diameter: float, gap: float, box=None,
                 step: float = 1.0, max_iter: int = 2000, smooth: float = 1.0,
                 tick=None, walls: _Walls | None = None):  # fmt: skip
    """Move fibres apart, keeping their diameter, until every two are at least
    ``diameter + gap`` apart in every section and halfway between sections.

    Fibres too close are pushed apart pair by pair, by at most ``step`` a round
    (:func:`_separate`), each pair along one direction for the whole length (its mean
    direction: :func:`_pair_directions`), so no two fibres swap sides between sections.
    The shifts are then smoothed along z (Gaussian of ``smooth`` sections), so a
    trajectory bends smoothly around a conflict and stays as measured where there is
    none, and the sections separated again. ``c``: ``(F, Z, 2)`` centres; with ``box``
    ``(H, W)`` the distances are periodic.

    Each sweep matches the sections to the points between them in rounds, until they
    match to ``_COUPLING_TOL`` of the separation, or ``_COUPLING_STALL`` rounds have not
    improved the match (the pushes going round in circles in a dense cluster), at most
    ``_COUPLING`` rounds; what is left too close is caught by the checks after it.

    ``tick(sweep, round, section, sections)``, if given, is called before each section is
    separated (``sweep`` 1: as measured, 2: after smoothing; ``round`` of matching the
    sections to the points between them).

    ``walls`` (:class:`_Walls`), if given, are kept to while separating: the fibres
    crossing a side keep crossing it, the others clear of it, so moving them off the
    sides afterwards does not bring them back together.

    Returns the moved centres and the fibres still too close (none if all resolved).
    """
    from scipy.ndimage import gaussian_filter1d

    target = (diameter + gap) * (1 + 1e-4)
    period = None if box is None else np.asarray(box, float)
    directions = _pair_directions(c, 1.5 * target, period)
    def separate_all(pos, sweep):
        # the sections and the points halfway between them (the loft passes near both)
        mid = 0.5 * (pos[:, 1:] + pos[:, :-1])
        both = np.empty((pos.shape[0], 2 * pos.shape[1] - 1, 2))
        both[:, ::2], both[:, 1::2] = pos, mid
        best, stalled = np.inf, 0
        for rnd in range(_COUPLING):
            for j in range(both.shape[1]):
                if tick is not None:
                    tick(sweep, rnd + 1, j, both.shape[1])
                project = None if walls is None else partial(walls.project, col=j)
                both[:, j], _ = _separate(both[:, j], target, period, step, max_iter,
                                          directions, project)  # fmt: skip
            # the sections take the moves of the midpoints around them
            fix = both[:, 1::2] - 0.5 * (both[:, 2::2] + both[:, :-2:2])
            worst = np.abs(fix).max()
            if worst < _COUPLING_TOL * target:
                break
            if worst < 0.9 * best:
                best, stalled = worst, 0
            else:
                stalled += 1
                if stalled >= _COUPLING_STALL:  # going round in circles: stop here
                    break
            both[:, ::2][:, :-1] += 0.5 * fix
            both[:, ::2][:, 1:] += 0.5 * fix
            both[:, 1::2] = 0.5 * (both[:, 2::2] + both[:, :-2:2])
        return both[:, ::2]

    moved = separate_all(c, 1)
    if smooth > 0 and c.shape[1] > 2:
        shift = gaussian_filter1d(moved - c, smooth, axis=1, mode="nearest")
        moved = separate_all(c + shift, 2)
    _, pairs, limit = _radii(moved, diameter, gap, box)
    still = np.unique(pairs[limit < diameter / 2 - 1e-6].ravel()) if len(pairs) else []
    return moved, np.asarray(still, int)


class _Walls:
    """Where each fibre must stay with respect to the sides and the corners of the region
    (see :func:`_settle_at_sides`): for each fibre and side it comes near, decided once
    whether it crosses that side or stays clear of it. :meth:`project` then moves the
    centres of one section (or of a point between sections) to where the decisions hold,
    so separating the fibres from each other (:func:`_shift_apart`) can keep to them."""

    def __init__(self, c: np.ndarray, radii: np.ndarray, width: float, height: float,
                 margin: float, periodic: bool = False,
                 zs: np.ndarray | None = None):  # fmt: skip
        self.radii, self.margin, self.periodic = np.asarray(radii, float), margin, periodic
        self.width, self.height = width, height
        r = self.radii[:, None]
        # per side: (axis, k, decision, zone, bound). decision per fibre: 1 crossing,
        # 0 clear, -1 never near it. zone (F, Z): the sections near the side, decided
        # once here with the decision, so settling never spreads along a fibre. bound
        # (F, Z): for a crossing fibre, the farthest from the side each section outside
        # its zone may be: just clear of the band around the side (radius + margin) next
        # to the zone, more by ``margin`` per section spacing further away, so a fibre
        # drifting onto a side is drawn to it over a few sections and crosses the band in
        # one step of twice the margin (no section grazes it), not in one jump from
        # wherever it was (``zs``: the sections' z; without it, no such approach)
        self.sides = []
        z = None if zs is None else np.asarray(zs, float)
        step = None if z is None or len(z) < 2 else float(np.median(np.diff(z)))
        for axis, size in ((1, width), (0, height)):  # columns: x sides; rows: y sides
            for k, signed in enumerate(self._signed(c[..., axis], size)):
                dist = np.abs(signed)
                near = dist < r + 2 * margin
                mean = np.where(near, dist, 0.0).sum(1) / np.maximum(near.sum(1), 1)
                decision = np.where(near.any(axis=1), (mean < self.radii).astype(int), -1)
                zone = near & (decision[:, None] >= 0)
                bound = np.full(zone.shape, np.inf)
                if step is not None and z.shape[0] == zone.shape[1]:
                    for f in np.flatnonzero((decision == 1) & zone.any(axis=1)):
                        gap = np.abs(z[:, None] - z[None, zone[f]]).min(axis=1)
                        bound[f] = self.radii[f] + margin + margin * np.maximum(
                            gap - step, 0.0) / step
                self.sides.append((axis, k, decision, zone, bound))

    def take(self, index) -> "_Walls":
        """The walls of the fibres ``index`` only (as the centres are subset)."""
        out = object.__new__(_Walls)
        out.__dict__.update(self.__dict__)
        out.radii = self.radii[index]
        out.sides = [(a, k, d[index], zn[index], b[index]) for a, k, d, zn, b in self.sides]
        return out

    def _signed(self, v, size):
        if self.periodic:
            # one seam: the signed distance of the centre from it, in (-size/2, size/2]
            return [np.mod(v + size / 2, size) - size / 2]
        return [v, size - v]  # distances to the two sides (negative: outside)

    def _at(self, zone, bound, shape, col):
        """The zone and bound of the centres ``shape`` given: all sections ``(F, Z, 2)``,
        or column ``col`` of the sections and the points halfway between them (as
        :func:`_shift_apart` separates them); else ``None`` (decided by distance)."""
        if len(shape) == 3 and shape[1] == zone.shape[1]:
            return zone, bound, np.ones(zone.shape, bool)
        if len(shape) == 2 and col is not None:
            a, b = col // 2, (col + 1) // 2
            za, zb = zone[:, a], zone[:, b]
            # halfway between a section in the zone and one outside, the surface crosses
            # the band: left free there
            return za & zb, 0.5 * (bound[:, a] + bound[:, b]), za == zb
        return None

    def project(self, pos: np.ndarray, col: int | None = None) -> np.ndarray:
        """The centres ``(F, 2)`` ``(row, column)`` (or ``(F, Z, 2)``) moved to keep the
        decisions, by the margin. ``col``: for ``(F, 2)``, which section (even) or point
        halfway between sections (odd) they are, in the order of :func:`_shift_apart`."""
        out = np.array(pos, float)
        r = self.radii.reshape((-1,) + (1,) * (out.ndim - 2))
        m = self.margin
        for _ in range(4):
            before = out.copy()
            for axis, k, decision, zone, bound in self.sides:
                size = self.width if axis == 1 else self.height
                signed = self._signed(out[..., axis], size)[k]
                dist = np.abs(signed)
                dec = decision.reshape(r.shape)
                at = self._at(zone, bound, out.shape, col)
                if at is None:  # where: decided by distance, as the decision was
                    inside, limit, held = dist < r + 2 * m, np.inf, True
                else:
                    inside, limit, held = at
                # crossing: across by the margin in its zone; outside it, out of the band
                # around the side and within the bound (drawn towards the side). Clear:
                # clear by the margin everywhere
                band = (dist > r - m) & (dist < r + m)
                cross = np.where(inside, np.minimum(dist, r - m),
                                 np.minimum(np.where(band, r + m, dist), limit))
                want = np.where(dec == 1, cross, np.maximum(dist, r + m))
                want = np.where((dec >= 0) & held, want, dist)
                # away from the side (or seam) on the side of it the centre is on; the
                # distance to the far side x (or y) = size grows as the centre goes down
                side = np.where(signed >= 0, 1.0, -1.0) * (-1.0 if k == 1 else 1.0)
                out[..., axis] += side * (want - dist)
            if self.periodic:
                corners = [(0.0, 0.0)]  # the nearest corner of the lattice of seams
            else:
                corners = [(0.0, 0.0), (0.0, self.width), (self.height, 0.0),
                           (self.height, self.width)]  # fmt: skip
            for cy, cx in corners:
                vec = out - np.array([cy, cx])
                if self.periodic:
                    vec[..., 0] = np.mod(vec[..., 0] + self.height / 2, self.height) - (
                        self.height / 2)
                    vec[..., 1] = np.mod(vec[..., 1] + self.width / 2, self.width) - (
                        self.width / 2)
                dist = np.hypot(vec[..., 0], vec[..., 1])
                # crossing both sides of a corner, the surface must not pass near the
                # corner (the edge along z): within the band around it, the corner is
                # brought inside by the margin (moving the centre towards it, which keeps
                # it crossing both); outside the band it is left where it is, so the
                # fibre moves by twice the margin at most, as at a side
                both = (np.abs(vec[..., 0]) < r) & (np.abs(vec[..., 1]) < r)
                near = both & (dist > r - m) & (dist < r + m)
                change = np.where(near, (r - m) - dist, 0.0)
                out += change[..., None] * vec / np.maximum(dist, 1e-12)[..., None]
            if np.abs(out - before).max() < 1e-9:
                break
        return out


def _smooth_moves(c, base, kept, radii, zs, smooth, d, gap, clearance, min_diameter, box2,
                  width, height, periodic, report, passes: int = 3,
                  walls: _Walls | None = None):  # fmt: skip
    """Smooth the moves ``c - base`` along z (Gaussian of ``smooth`` slices), then
    separate the fibres again and settle them at the sides (keeping each fibre crossing
    a side or clear of it as it is), ``passes`` times; any fibres still too close at the
    end are dropped. Returns the centres, the indices of the lines kept and the radii."""
    from scipy.ndimage import gaussian_filter1d

    # the sections are evenly spaced but for the ones beyond the ends and any added
    sigma = smooth / float(np.median(np.diff(zs)))
    if walls is None:
        walls = _Walls(c, radii, width, height, 0.1 * d, periodic, zs)
    for k in range(passes):
        report(0, 0, f"Smoothing the moves along the fibres: pass {k + 1} of {passes}")
        c = walls.project(base + gaussian_filter1d(c - base, sigma, axis=1, mode="nearest"))
        c, _ = _shift_apart(c, d, clearance, box2, smooth=0.0, walls=walls)
    c = walls.project(c)
    again = _drop_conflicts(c, zs, d, gap, min_diameter, box2)
    c, kept = c[again], kept[again]
    radii, _, _ = _radii(c, d, gap, box2)
    return c, kept, radii


def _settle_at_sides(c: np.ndarray, radii: np.ndarray, width: float, height: float,
                     margin: float, periodic: bool = False,
                     walls: _Walls | None = None) -> tuple[np.ndarray, int]:  # fmt: skip
    """Keep every fibre clear of tangency with the sides and the corners along its whole
    length.

    OpenCASCADE cannot cut reliably a surface that grazes a plane, and a fibre drifting
    across a side grazes it somewhere, from within the region or from without (its centre
    outside, a sliver of it inside). So for each fibre and side it comes within
    ``radius + 2 margin`` of, it is decided once whether it crosses that side (if its
    centre is on average less than a radius from it there) or not, and the sections where
    it is less than ``margin`` from that are moved: a crossing fibre to cross by at least
    ``margin``, the others to stay clear by ``margin``. Then the corners (the edges along
    z where two sides meet): a fibre whose surface passes through a corner leaves slivers
    there that differ from corner to corner, so where a fibre crosses both sides of a
    corner and the corner is less than ``margin`` from its surface, it is drawn straight
    towards the corner until the corner is ``margin`` within it (it then still crosses
    both); a corner farther outside is left there. For a periodic region the seams count (a fibre and
    its copies move alike). ``c``: ``(F, Z, 2)`` ``(row, column)``; ``walls``: the
    decisions made already (:class:`_Walls`), else made here.

    Returns the centres and the number of fibres moved.
    """
    if walls is None:
        walls = _Walls(c, radii, width, height, margin, periodic)
    out = walls.project(c)
    moved = np.abs(out - c).max(axis=(1, 2)) > 1e-9
    return out, int(moved.sum())


# --- the mesh ----------------------------------------------------------------------------


def fibre_mesh(
    centres: np.ndarray,
    offsets: np.ndarray,
    shape: tuple[int, int, int],
    diameter: float,
    size: float | None = None,
    sections: float | None = None,
    gap: float | None = None,
    min_diameter: float | None = None,
    order: int = 1,
    optimize: bool = True,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    threads: int = 0,
    progress: Callable[[int, int], None] | None = None,
    periodic: bool = False,
    periodic_length: float | None = None,
    periodic_band: float | None = None,
    resolve: str = "shift",
    fibre_size: float | None = None,
    curvature: int = 16,
    target_elements: int | None = None,
    aspect: float = 1.0,
    smooth: float | None = None,
    side_margin: float | None = None,
) -> FeMesh:
    """A conforming tetrahedral mesh of the fibres and the matrix of a stack (gmsh).

    Parameters
    ----------
    centres, offsets
        Centre lines in the stack's voxels, points ``(slice, row, column)``; the fibres
        run along the slices (z).
    shape
        ``(n, H, W)`` of the stack: the region meshed is ``[0, W] x [0, H] x [0, n]``.
    diameter
        Fibre diameter [voxels].
    size
        Element size in the matrix away from the fibres [voxels]; default
        ``diameter / 4``.
    fibre_size
        Element size in the fibres' cores [voxels]; default ``2 size``.
    curvature
        Elements around a fibre's circumference: the size at the fibres' surfaces,
        ``pi diameter / curvature`` (at most ``size``). The sizes are graded by the
        distance to the nearest fibre surface: they grow from the surfaces' by half the
        distance, up to ``size`` in the matrix and ``fibre_size`` in the fibres, and a gap
        of matrix between two fibres has at least two elements across.
    target_elements
        Aim at about this many elements: the sizes are scaled together (their ratios
        kept; at least 6 elements around a circumference), first from an estimate, then
        the mesh made again, a few times, until its number of elements is within 10 % of
        this (or the passes run out). None: mesh once with the sizes given.
    aspect
        Elements this many times longer along the fibres (z) than across: the sizes above
        are across; along z they are ``aspect`` times longer, so the elements number
        about ``aspect`` times fewer. The region is meshed squeezed along z by
        ``aspect`` and stretched back, so the qualities reported are those of the
        squeezed elements (as if they were not meant to be long). 1: isotropic.
    sections
        Distance between the circles a fibre is lofted through [slices]; default
        ``diameter``.
    smooth
        With ``resolve="shift"``: the moves of the fibres (apart from each other and off
        the sides) are smoothed along z, Gaussian of this standard deviation [slices],
        and the fibres separated and settled again, a few times, so the trajectories
        bend gently where they were moved. Default ``diameter``; 0: not smoothed.
    side_margin
        How far from grazing a side of the region the fibres are kept [voxels]: a fibre
        clear of a side stays at least this beyond touching it, and a fibre crossing a
        side crosses it by at least this at every section, so it passes the band of twice
        this around the side in one section step (tilted there by about twice this over
        the section spacing). Smaller: less tilt where a fibre crosses a side, but the
        surfaces cut more nearly tangent to the side, which OpenCASCADE and gmsh may fail
        on. Default ``0.1 diameter``.
    gap
        Least matrix width kept between fibres [voxels]; default ``0.05 diameter``.
    min_diameter
        With ``resolve="shrink"``: the smallest diameter a fibre may be shrunk to
        [voxels]; a fibre that would have to shrink further is dropped. Default
        ``0.8 diameter``.
    order
        1: linear tetrahedra (TET4); 2: quadratic (TET10).
    optimize
        Improve the elements with gmsh's Netgen optimiser (slower, better quality); for a
        periodic mesh gmsh's own optimiser, which keeps the sides matched.
    spacing
        Voxel size ``(z, y, x)``: the physical units of the mesh. ``x`` and ``y`` must be
        equal (the fibres' circles).
    origin
        Voxel index ``(z, y, x)`` of the stack's first voxel in the volume.
    threads
        Threads for gmsh; 0: its default.
    progress
        ``progress(done, total, text)`` as it goes: ``text`` says the step (placing the
        fibres, their surfaces, cutting the box, meshing, ...) and ``done`` of ``total``
        how far it is; ``total`` 0 for a step whose length is not known (gmsh's).
    periodic
        Enforce periodicity across the sides: the trajectories are made continuous across
        them (:func:`~.periodic.periodic_lines`, with ``periodic_length`` and
        ``periodic_band``), fibres doubled across the sides are dropped (more fibres than
        the interior's number density gives the cell, a copy within half a diameter of
        another fibre: :func:`_doubled`, counted in ``info["fibres_doubled"]``), distances
        are periodic, a fibre crossing a side also enters
        through the opposite one, and the mesh is periodic: the nodes of opposite sides
        match by translation (:attr:`FeMesh.periodic`). The top and bottom are not.
    resolve
        Fibres closer than ``diameter + gap``: ``"shift"`` moves them apart, keeping their
        diameter, to leave at least ``max(gap, 0.4 size)`` of matrix (``size`` as
        scaled for ``target_elements``) (thinner gaps make
        poor elements; :func:`_shift_apart`; any left too close are dropped), ``"shrink"``
        shrinks them, down to ``min_diameter``, dropping the ones that would need more.

    Raises
    ------
    ValueError
        Bad settings, or no fibre left.
    RuntimeError
        gmsh failed (the message says where).
    """
    import gmsh

    d = float(diameter)
    if d <= 0:
        raise ValueError(f"diameter must be > 0, got {d}")
    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order}")
    sz, sy, sx = (float(v) for v in spacing)
    if not np.isclose(sx, sy):
        raise ValueError(f"the in-plane voxel must be square, got {sx} x {sy}")
    size = 0.25 * d if size is None else float(size)
    fibre_size = 2.0 * size if fibre_size is None else float(fibre_size)
    if size <= 0 or fibre_size <= 0:
        raise ValueError(f"element sizes must be > 0, got {size} and {fibre_size}")
    curvature = int(curvature)
    if curvature < 3:
        raise ValueError(f"curvature must be at least 3 elements, got {curvature}")
    aspect = float(aspect)
    if not 1.0 <= aspect <= 20.0:
        raise ValueError(f"aspect must be in [1, 20], got {aspect}")
    if target_elements is not None and target_elements < 1000:
        raise ValueError(f"target_elements must be at least 1000, got {target_elements}")
    sections = d if sections is None else float(sections)
    smooth = d if smooth is None else float(smooth)
    if smooth < 0:
        raise ValueError(f"smooth must be >= 0, got {smooth}")
    gap = 0.05 * d if gap is None else float(gap)
    side_margin = 0.1 * d if side_margin is None else float(side_margin)
    if not 0 < side_margin < d / 2:
        raise ValueError(f"side_margin must be in (0, diameter / 2), got {side_margin}")
    min_diameter = 0.8 * d if min_diameter is None else float(min_diameter)
    if not 0 < min_diameter <= d:
        raise ValueError(f"min_diameter must be in (0, diameter], got {min_diameter}")
    if resolve not in ("shift", "shrink"):
        raise ValueError(f"resolve must be 'shift' or 'shrink', got {resolve!r}")
    n, h, w = shape
    oz, oy, ox = (float(v) for v in origin)
    scale = 1.0  # of the sizes given, for target_elements
    if target_elements is not None:  # a first guess, so the gaps fit the sizes meshed
        scale = _size_scale(len(offsets) - 1, shape, d, size, fibre_size,
                            target_elements * aspect)
    timing = {}
    t0 = time.perf_counter()

    def report(done: int, total: int, text: str) -> None:
        if progress is not None:
            progress(done, total, text)

    # sections along z: beyond both ends, so the box cuts the fibres cleanly
    base_zs = np.concatenate(
        [[-2.0], np.linspace(0.0, n, max(1, round(n / sections)) + 1), [n + 2.0]]
    )  # evenly spaced: sections close together make the lofted surfaces wiggle
    zs = base_zs
    box2 = (float(h), float(w)) if periodic else None
    periodic_info: dict = {}
    shift_info: dict = {}
    centres = np.asarray(centres, np.float64)
    offsets = np.asarray(offsets, np.int64)
    n_lines = len(offsets) - 1
    alive = np.arange(n_lines)  # the lines not thinned out of a jam (nor doubled)
    thin_max = max(1, int(_THIN_MAX * n_lines))
    doubled = 0  # periodic: lines dropped as doubled across the sides (:func:`_doubled`)
    for refinement in range(5):
        report(0, 0, f"Placing the fibres at {len(zs)} sections")
        c = _lines_at(centres, offsets, zs)[alive]
        if periodic:
            from .periodic import periodic_lines

            report(0, 0, "Making the trajectories periodic across the sides")
            c, periodic_info = periodic_lines(c, zs, shape, d, periodic_length, periodic_band)
            if refinement == 0:  # doubled across the sides: dropped once, made periodic again
                drop = _doubled(c, zs, shape, d, d + max(gap, 0.4 * scale * size))
                if len(drop):
                    alive = np.delete(alive, drop)
                    doubled = len(drop)
                    report(0, 0, f"Dropping {doubled} fibres doubled across the sides")
                    c = _lines_at(centres, offsets, zs)[alive]
                    c, periodic_info = periodic_lines(c, zs, shape, d, periodic_length,
                                                      periodic_band)  # fmt: skip
            periodic_info["fibres_doubled"] = doubled
        if resolve != "shift":
            break
        before = c
        # shifted fibres keep a little more matrix than the least gap: elements in a gap
        # much thinner than their size are poor
        clearance = max(gap, 0.4 * scale * size)

        def tick(sweep, rnd, j, total, refinement=refinement):
            report(j, total, f"Moving fibres apart: pass {refinement + 1}, sweep {sweep}, "
                             f"round {rnd}, section {j + 1} of {total}")  # fmt: skip

        while True:
            shifted, _ = _shift_apart(c, d, clearance, box2, tick=tick)
            _, pairs, limit = _radii(shifted, d, clearance, box2)
            jam = pairs[limit < d / 2.0 - 1e-6]
            if len(jam) == 0:
                break
            # packed too densely to leave the clearance between all: thin the jam out
            thinned = n_lines - len(alive) - doubled
            room = thin_max - thinned
            if room <= 0:
                raise ValueError(
                    f"the fibres are packed too densely to keep {clearance:.2f} px of "
                    f"matrix between them all: dropping {thinned} of {n_lines} (the most "
                    f"allowed, {100 * _THIN_MAX:g} %) did not free them. Use a smaller "
                    "diameter or gap"
                )
            count = min(room, max(1, int(_THIN_STEP * n_lines)))
            drop = _thinning(jam, _stray(c, zs), count)
            keep = np.setdiff1d(np.arange(len(c)), drop)
            alive, c, before = alive[keep], c[keep], before[keep]
            report(0, 0, f"Thinning out a jam: {n_lines - len(alive)} fibres dropped")
        c = shifted
        report(0, 0, "Checking the surfaces between the sections")
        # the surfaces pass smoothly through the sections: where two would come closer
        # than half the gap between sections, a section is added there and all redone
        dips = _dips(c, zs, d, 0.5 * clearance, box2)
        if len(dips) == 0 or refinement == 4:
            break
        zs = np.unique(np.concatenate([zs, 0.5 * (zs[dips] + zs[dips + 1])]))
    if resolve == "shift":
        moved = np.hypot(*(c - before).transpose(2, 0, 1)).max(axis=1)
        shifted = moved > 0.01
        shift_info = {
            "fibres_shifted": int(shifted.sum()),
            "shift_clearance": clearance,
            "shift_max": float(moved.max()) if len(moved) else 0.0,
            "shift_mean": float(moved[shifted].mean()) if shifted.any() else 0.0,
            "sections_added": int(len(zs) - len(base_zs)),
            "fibres_thinned": int(n_lines - len(alive) - doubled),
        }
        min_diameter = d * (1 - 1e-6)  # keep the diameter: drop what is still too close
    report(0, 0, "Dropping the fibres still too close")
    kept = _drop_conflicts(c, zs, d, gap, min_diameter, box2)
    if len(kept) == 0:
        raise ValueError("no fibre left to mesh")
    c, local, kept = c[kept], kept, alive[kept]  # kept: indices of the lines given
    radii, _, _ = _radii(c, d, gap, box2)
    # settling a fibre off a side may bring it too close to another: shift them apart
    # again (when shifting), keeping to the sides as settled (each fibre crossing a side
    # or clear of it, decided once), and settle again, a few times, before dropping any.
    # The last round settles and drops: shifting after it could bring back grazing
    settled = 0
    rounds = 6
    walls = _Walls(c, radii, float(w), float(h), side_margin, periodic, zs)
    for rnd in range(rounds):
        report(0, 0, f"Keeping the fibres clear of the sides: round {rnd + 1}")
        c, moved_now = _settle_at_sides(c, radii, float(w), float(h), side_margin, periodic,
                                        walls)  # fmt: skip
        settled = max(settled, moved_now)
        again = _drop_conflicts(c, zs, d, gap, min_diameter, box2)
        if len(again) == len(c) or resolve != "shift" or rnd == rounds - 1:
            break

        def tick(sweep, r, j, total, rnd=rnd):
            report(j, total, f"Moving fibres apart off the sides: round {rnd + 1}, sweep "
                             f"{sweep}, round {r}, section {j + 1} of {total}")  # fmt: skip

        c, _ = _shift_apart(c, d, clearance, box2, tick=tick, walls=walls)
    c, local, kept = c[again], local[again], kept[again]
    radii, _, _ = _radii(c, d, gap, box2)
    if resolve == "shift" and smooth > 0 and len(zs) > 2:
        c, kept, radii = _smooth_moves(c, before[local], kept, radii, zs, smooth, d, gap,
                                       clearance, min_diameter, box2, float(w), float(h),
                                       periodic, report,
                                       walls=walls.take(again))  # fmt: skip

    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        if threads:
            gmsh.option.setNumber("General.NumThreads", threads)
        gmsh.model.add("ud_fibres")
        occ = gmsh.model.occ
        # meshed squeezed along z by the aspect, stretched back after: elements long
        # along the fibres
        gz = sz / aspect
        box = occ.addBox(ox * sx, oy * sy, oz * gz, w * sx, h * sy, n * gz)
        solids, solid_fibre = [], []
        shifts = [(0.0, 0.0)]
        if periodic:  # copies of the fibres crossing a side, entering through the other
            shifts = [(a * h, b * w) for a in (-1, 0, 1) for b in (-1, 0, 1)]
        for f in range(len(c)):
            report(f, len(c), f"Building the fibres' surfaces: {f + 1} of {len(c)}")
            rs = np.full(len(zs), radii[f])
            # a copy is built if it comes within a diameter of the region in some
            # section: between sections the lofted surface may bulge into the region, and
            # the opposite side must then hold the same cut (else the sides do not match);
            # a copy that stays outside is removed with the other outside pieces
            reach = rs + d
            near = [
                (dyy, dxx) for dyy, dxx in shifts
                if ((c[f, :, 1] + dxx + reach > 0) & (c[f, :, 1] + dxx - reach < w)
                    & (c[f, :, 0] + dyy + reach > 0) & (c[f, :, 0] + dyy - reach < h)).any()
            ]  # fmt: skip
            if not near:
                continue
            # the fibre is lofted once; its periodic copies are exact translates of it.
            # Lofting each copy on its own fits slightly different surfaces (the B-spline
            # approximation depends on where the sections are), and a fibre grazing a
            # side then cuts the two sides in visibly different faces, which cannot be
            # paired
            wires = []
            for j, zz in enumerate(zs):
                circle = occ.addCircle(
                    (c[f, j, 1] + ox) * sx, (c[f, j, 0] + oy) * sy, (zz + oz) * gz, rs[j] * sx
                )
                wires.append(occ.addCurveLoop([circle]))
            base = occ.addThruSections(wires, makeSolid=True, makeRuled=False)[0][1]
            for dyy, dxx in near:
                if (dyy, dxx) == (0.0, 0.0):
                    solids.append(base)
                else:
                    copy = occ.copy([(3, base)])
                    occ.translate(copy, dxx * sx, dyy * sy, 0.0)
                    solids.append(copy[0][1])
                solid_fibre.append(f)
            if (0.0, 0.0) not in near:
                occ.remove([(3, base)], recursive=True)
        timing["geometry"] = time.perf_counter() - t0
        report(0, 0, f"Cutting the box by {len(solids)} fibre solids (gmsh)")
        _, pieces = occ.fragment([(3, box)], [(3, s) for s in solids])
        occ.synchronize()
        in_box = {t for _, t in pieces[0]}  # the pieces of the box: what is meshed
        fibre_of: dict[int, int] = {}
        for k in range(len(solids)):
            for _, t in pieces[1 + k]:
                fibre_of.setdefault(t, solid_fibre[k])
        outside = [(3, t) for _, t in gmsh.model.getEntities(3) if t not in in_box]
        occ.remove(outside, recursive=True)
        occ.synchronize()
        timing["fragments"] = time.perf_counter() - t0 - sum(timing.values())
        bounds = (ox * sx, (ox + w) * sx, oy * sy, (oy + h) * sy)
        if periodic:
            report(0, 0, "Matching the opposite sides")
        slaves = _set_periodic(gmsh, occ, bounds) if periodic else []

        # sizes graded by the distance to the nearest fibre surface, on a grid over the
        # box (gmsh's Structured field): fine at the surfaces and across thin gaps of
        # matrix, growing into the matrix and into the fibres' cores
        report(0, 0, "Grading the element sizes")
        grid = _SizeGrid(c, zs, radii, shape, d, periodic, size, fibre_size, curvature,
                         aspect)
        fields = gmsh.model.mesh.field
        for key in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints",
                    "MeshSizeFromCurvature"):  # fmt: skip
            gmsh.option.setNumber(f"Mesh.{key}", 0)
        workdir = tempfile.mkdtemp(prefix="inspection_mesh_")

        def generate(scale: float) -> int:
            path = os.path.join(workdir, f"sizes_{len(counts)}.bin")
            lo, hi = grid.write(path, scale, (ox * sx, oy * sy, oz * gz), (sx, sy, gz))
            fs = fields.add("Structured")
            fields.setString(fs, "FileName", path)
            fields.setNumber(fs, "TextFormat", 0)
            fields.setNumber(fs, "SetOutsideValue", 1)
            fields.setNumber(fs, "OutsideValue", hi)
            fields.setAsBackgroundMesh(fs)
            gmsh.option.setNumber("Mesh.MeshSizeMax", hi)
            gmsh.option.setNumber("Mesh.MeshSizeMin", 0.5 * lo)
            try:
                gmsh.model.mesh.generate(3)
            except Exception as exc:  # name the fibres (or sides) whose surfaces clash
                import re

                where = []
                for tag in map(int, re.findall(r"surface (\d+)", str(exc))):
                    up, _ = gmsh.model.getAdjacencies(2, tag)
                    owners = sorted({int(kept[fibre_of[v]]) for v in up if v in fibre_of})
                    bb = np.array(gmsh.model.getBoundingBox(2, tag))
                    bb[[2, 5]] *= aspect  # as stretched back
                    bb = [round(float(v), 1) for v in bb]
                    where.append(f"surface {tag}: fibres {owners or 'none (a side)'}, box {bb}")
                raise RuntimeError(f"{exc} [{'; '.join(where)}]") from exc
            return int(sum(len(gmsh.model.mesh.getElementsByType(4, t)[0])
                           for t in in_box))  # fmt: skip

        counts: list[int] = []
        scales: list[float] = []
        try:
            if target_elements is not None:  # the grid's estimate, better than the first
                scale = grid.scale_for(target_elements)
            report(0, 0, "Meshing in 3D (gmsh)")
            counts.append(generate(scale))
            scales.append(scale)
            if target_elements is not None:
                for _ in range(_TARGET_PASSES - 1):
                    if abs(counts[-1] / target_elements - 1.0) <= _TARGET_TOLERANCE:
                        break
                    if len(counts) == 1:  # the estimate, corrected by the meshing
                        bias = counts[-1] / grid.estimate(scales[-1])
                        scale = grid.scale_for(target_elements / bias)
                    else:  # count ~ scale^-p, p from the last two meshings
                        p = -np.log(counts[-1] / counts[-2]) / np.log(scales[-1] / scales[-2])
                        p = float(np.clip(p, 1.5, 3.5))
                        scale = scales[-1] * (counts[-1] / target_elements) ** (1.0 / p)
                    report(0, 0, f"Meshing in 3D (gmsh) again: {counts[-1]:,} elements, "
                                 f"aiming at {target_elements:,}")  # fmt: skip
                    gmsh.model.mesh.clear()
                    counts.append(generate(scale))
                    scales.append(scale)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        timing["mesh"] = time.perf_counter() - t0 - sum(timing.values())
        report(0, 0, "Optimising the elements (gmsh)" if optimize else "Finishing the mesh")
        if optimize:  # Netgen does not keep a periodic mesh periodic (it hangs): gmsh's own
            gmsh.model.mesh.optimize("" if periodic else "Netgen")
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        timing["optimisation"] = time.perf_counter() - t0 - sum(timing.values())
        report(0, 0, "Collecting the nodes and elements")

        tags, coords, _ = gmsh.model.mesh.getNodes()
        index = np.full(int(tags.max()) + 1, -1, np.int64)
        index[tags] = np.arange(len(tags))
        points = coords.reshape(-1, 3).copy()
        points[:, 2] *= aspect  # stretched back: z = (slice + oz) * sz
        etype = 4 if order == 1 else 11  # gmsh: 4-node and 10-node tetrahedra
        k = 4 if order == 1 else 10
        cells, owner, quality = [], [], []
        for _, vol in gmsh.model.getEntities(3):
            etags, enodes = gmsh.model.mesh.getElementsByType(etype, vol)
            if len(etags) == 0:
                continue
            cells.append(index[np.asarray(enodes, np.int64)].reshape(-1, k))
            owner.append(np.full(len(etags), fibre_of.get(vol, -1)))
            quality.append(gmsh.model.mesh.getElementQualities(etags, "gamma"))
        pairs = []
        for slave, axis in slaves:
            _, nodes, master_nodes, _ = gmsh.model.mesh.getPeriodicNodes(2, slave, True)
            if len(nodes):
                pairs.append(np.column_stack([index[np.asarray(master_nodes, np.int64)],
                                              index[np.asarray(nodes, np.int64)],
                                              np.full(len(nodes), axis)]))  # fmt: skip
    except Exception as exc:  # gmsh raises plain Exceptions
        if type(exc) is not Exception and not isinstance(exc, RuntimeError):
            raise  # not gmsh's: e.g. the progress callback stopping the run
        raise RuntimeError(f"gmsh: {exc}") from exc
    finally:
        gmsh.finalize()

    cells = np.vstack(cells)
    used, inverse = np.unique(cells, return_inverse=True)  # nodes of the elements only
    points, cells = points[used], inverse.reshape(cells.shape)
    pair_array = None
    if periodic:
        renumber = np.full(len(index), -1, np.int64)
        renumber[used] = np.arange(len(used))
        pair_array = np.unique(np.vstack(pairs), axis=0) if pairs else np.zeros((0, 3), int)
        pair_array[:, :2] = renumber[pair_array[:, :2]]
        pair_array = pair_array[(pair_array[:, :2] >= 0).all(axis=1)].astype(np.int32)
        # each slave node exactly its master translated: gmsh copies the corners to
        # rounding, but places the midside nodes of a quadratic mesh on each side's own
        # surfaces, which OpenCASCADE approximated apart by up to a few micrometres
        period = (w * sx, h * sy)
        for axis in (0, 1):
            sel = pair_array[pair_array[:, 2] == axis]
            points[sel[:, 1]] = points[sel[:, 0]]
            points[sel[:, 1], axis] -= period[axis]
    if order == 2:
        cells = cells[:, _TET10_FROM_GMSH]
    local = np.concatenate(owner)
    quality = np.concatenate(quality)
    vol = _volumes(points, cells[:, :4])
    neg = vol < 0
    if neg.any():
        cells[neg] = cells[neg][:, [0, 2, 1, 3] if k == 4 else _TET10_FLIP]
        vol = np.abs(vol)
    material = (local >= 0).astype(np.int8)

    # fibre directions at each element's height, in physical units
    direction = np.zeros((len(cells), 3), np.float32)
    fib = np.flatnonzero(local >= 0)
    zc = points[cells[fib, :4], 2].mean(axis=1) / sz - oz  # slice coordinate
    seg = np.clip(np.searchsorted(zs, zc) - 1, 0, len(zs) - 2)
    f = local[fib]
    dc = (c[f, seg + 1] - c[f, seg]) / (zs[seg + 1] - zs[seg])[:, None]  # (row, col)/slice
    vec = np.column_stack([dc[:, 1] * sx, dc[:, 0] * sy, np.full(len(f), sz)])
    direction[fib] = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    timing["output"] = time.perf_counter() - t0 - sum(timing.values())
    report(1, 1, "Done")

    shrunk = radii < d / 2.0 - 1e-9
    info = {
        "ele_type": "TET4" if order == 1 else "TET10",
        "nodes": int(len(points)),
        "elements": int(len(cells)),
        "fibres": int(len(kept)),
        "fibres_dropped": int(len(offsets) - 1 - len(kept)),
        "fibres_shrunk": int(shrunk.sum()),
        "fibres_settled_at_sides": settled,
        "smallest_diameter": float(2 * radii.min()),
        "min_diameter": min_diameter,
        "resolve": resolve,
        **shift_info,
        "volume_fraction": float(vol[material == 1].sum() / vol.sum()),
        "quality_min": float(quality.min()),
        "quality_p1": float(np.percentile(quality, 1)),
        "quality_below_0.1": int((quality < 0.1).sum()),
        "diameter": d,
        **grid.sizes(scale),
        "size_scale": scale,
        "target_elements": target_elements,
        "mesh_passes": len(counts),
        "mesh_counts": counts,
        "aspect": aspect,
        "sections": sections,
        "smooth": smooth,
        "side_margin": side_margin,
        "gap": gap,
        "optimize": bool(optimize),
        "spacing": [sz, sy, sx],
        "origin": [oz, oy, ox],
        "seconds": {key: round(v, 2) for key, v in timing.items()},
        "periodic": bool(periodic),
        **periodic_info,
    }
    if pair_array is not None:
        info["periodic_pairs"] = int(len(pair_array))
    fibre_ids = np.where(local >= 0, kept[np.maximum(local, 0)], -1).astype(np.int32)
    return FeMesh(
        points, cells.astype(np.int32), material, fibre_ids, direction, info, info["ele_type"],
        pair_array,
    )  # fmt: skip


_GROWTH = 0.5  # element size grows by this times the distance from a fibre surface
_GAP_ELEMENTS = 2  # elements across a thin gap of matrix, at least
_GRID_POINTS = 2e7  # of the size grid, at most


class _SizeGrid:
    """Element sizes graded by the distance to the nearest fibre surface, on a grid over
    the box [voxels]: ``surface`` (from ``curvature``: elements around a circumference)
    at the surfaces, growing by :data:`_GROWTH` times the distance up to ``size`` in the
    matrix and ``fibre_size`` in a fibre's core; in the matrix also at most a
    :data:`_GAP_ELEMENTS`-th of the gap to the nearest two fibres. Scaled as a whole, for
    a number of elements; the circumference keeps at least 6 elements."""

    def __init__(self, c, zs, radii, shape, d, periodic, size, fibre_size, curvature,
                 aspect=1.0):
        n, h, w = shape
        self.d, self.size, self.fibre_size, self.aspect = d, size, fibre_size, aspect
        self.surface = min(size, np.pi * d / curvature)
        step = min(1.0, self.surface / 2.0)
        dz = max(step, d / 2.0)
        while (w / step + 1) * (h / step + 1) * (n / dz + 1) > _GRID_POINTS:
            step, dz = 1.25 * step, 1.25 * dz
        self.counts = (int(np.ceil(w / step)) + 1, int(np.ceil(h / step)) + 1,
                       int(np.ceil(n / dz)) + 1)  # fmt: skip
        nx, ny, nz = self.counts
        self.step = (w / (nx - 1), h / (ny - 1), n / (nz - 1))  # voxels: x, y, z
        cols, rows = np.meshgrid(np.linspace(0, w, nx), np.linspace(0, h, ny), indexing="ij")
        query = np.column_stack([rows.ravel(), cols.ravel()])  # x outer, y inner
        shifts = [(0.0, 0.0)]
        if periodic:
            shifts = [(a * h, b * w) for a in (-1, 0, 1) for b in (-1, 0, 1)]
        shifts = np.array(shifts)
        r = np.tile(radii, len(shifts))
        k = min(2, len(r))
        near = np.empty((2, nx * ny, nz), np.float32)  # signed distances, nearest two
        for iz, z in enumerate(np.linspace(0, n, nz)):
            j = int(np.clip(np.searchsorted(zs, z) - 1, 0, len(zs) - 2))
            t = (z - zs[j]) / (zs[j + 1] - zs[j])
            at = c[:, j] * (1 - t) + c[:, j + 1] * t  # (fibres, 2): row, col
            pts = (at[None] + shifts[:, None]).reshape(-1, 2)
            dist, idx = cKDTree(pts).query(query, k=k)
            dist, idx = dist.reshape(len(query), k), idx.reshape(len(query), k)
            sd = np.sort(dist - r[idx], axis=1)
            near[0, :, iz] = sd[:, 0]
            near[1, :, iz] = sd[:, -1] if k == 2 else np.inf
        self.near = near
        self.cell = float(np.prod(self.step))  # voxels per grid point

    def sizes(self, scale: float) -> dict:
        """The sizes at ``scale`` [voxels], and the elements around a circumference."""
        surface = min(scale * self.surface, np.pi * self.d / 6.0)
        return {
            "size": max(scale * self.size, surface),
            "fibre_size": max(scale * self.fibre_size, surface),
            "surface_size": surface,
            "curvature": int(round(np.pi * self.d / surface)),
        }

    def field(self, scale: float) -> np.ndarray:
        """The sizes on the grid [voxels], ``(nx, ny, nz)``."""
        z = self.sizes(scale)
        s1, s2 = self.near
        grow = z["surface_size"] + _GROWTH * np.abs(s1)
        gap = np.maximum(0.3 * z["surface_size"], (s1 + s2) / _GAP_ELEMENTS)
        matrix = np.minimum(np.minimum(z["size"], grow), gap)
        out = np.where(s1 < 0, np.minimum(z["fibre_size"], grow), matrix)
        return out.reshape(self.counts)

    def estimate(self, scale: float) -> float:
        """Elements a mesh of these sizes is expected to have."""
        return float((self.cell / self.field(scale).astype(np.float64) ** 3).sum()
                     / (_TETS_PER_VOLUME * self.aspect))

    def scale_for(self, target: float) -> float:
        """The scale whose estimate is ``target`` (the estimate falls as it grows)."""
        lo, hi = 1e-3, 1e3
        for _ in range(60):
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if self.estimate(mid) > target else (lo, mid)
        return float(np.sqrt(lo * hi))

    def write(self, path, scale, origin, spacing) -> tuple[float, float]:
        """The grid for gmsh (physical units), in its binary Structured format; returns
        the least and largest size."""
        sx, sy, sz = spacing
        values = self.field(scale).astype(np.float64) * sx  # the voxel is square in x, y
        with open(path, "wb") as f:
            np.asarray(origin, np.float64).tofile(f)
            np.array([self.step[0] * sx, self.step[1] * sy, self.step[2] * sz]).tofile(f)
            np.asarray(self.counts, np.int32).tofile(f)
            values.tofile(f)
        return float(values.min()), float(values.max())


_TARGET_PASSES = 4  # meshings at most, aiming at target_elements
_TARGET_TOLERANCE = 0.1
_TETS_PER_VOLUME = 0.25  # elements of size h: about volume / (this h^3), from gmsh's meshes
_TETS_ROUGH = 0.1  # the same for the rough first guess, before the sizes are graded


def _size_scale(
    lines: int, shape: tuple[int, int, int], d: float, size: float, fibre_size: float,
    target: int,
) -> float:  # fmt: skip
    """First guess of the factor on the element sizes giving ``target`` elements: from the
    volumes of matrix and fibres (all lines taken as fibres crossing the stack)."""
    n, h, w = shape
    total = float(n * h * w)
    fibres = min(0.8 * total, lines * np.pi * d * d / 4.0 * n)
    count = ((total - fibres) / size**3 + fibres / fibre_size**3) / _TETS_ROUGH
    return float((count / target) ** (1.0 / 3.0))


def _set_periodic(gmsh, occ, bounds) -> list[tuple[int, int]]:
    """Declare the surfaces on the sides ``x = x0`` and ``y = y0`` periodic copies of their
    translates on ``x = x1`` and ``y = y1``. Returns ``(slave surface, axis)``."""
    from scipy.spatial import cKDTree

    x0, x1, y0, y1 = bounds
    scale = max(x1 - x0, y1 - y0)
    tol = 1e-6 * scale
    # faces are told apart by their outlines, sampled along their boundary curves at
    # about ``step``: OpenCASCADE's areas and centres of mass of thin trimmed faces (a
    # strip of matrix between two fibres) can be off by over ten per cent, differently
    # on the two sides, while the outlines themselves agree
    step = 5e-4 * scale
    side: dict[str, list] = {k: [] for k in ("x0", "x1", "y0", "y1")}
    for _, tag in gmsh.model.getEntities(2):
        bx = np.array(gmsh.model.getBoundingBox(2, tag))
        for key, axis, value in (("x0", 0, x0), ("x1", 0, x1), ("y0", 1, y0), ("y1", 1, y1)):
            lo, hi = bx[axis], bx[axis + 3]
            if abs(lo - value) < 1e3 * tol and abs(hi - value) < 1e3 * tol:
                side[key].append((tag, bx, _outline(gmsh, tag, step)))
    slaves = []
    for axis, (lo, hi, shift) in enumerate((("x0", "x1", x1 - x0), ("y0", "y1", y1 - y0))):
        move = np.zeros(3)
        move[axis] = shift
        masters = [(m, mb, cKDTree(pts - move)) for m, mb, pts in side[hi]]
        taken: set[int] = set()
        for tag, bx, pts in side[lo]:
            # the translate of the face on the far side: the same extent, and an outline
            # through the same points. OpenCASCADE cuts the two sides independently and
            # approximates each intersection curve on its own (and parametrises it on its
            # own), so the outlines agree only to a few parts in a thousand of the box
            # where a fibre grazes the side; they must agree as closely as the extents
            best, best_d = None, np.inf
            for m, mb, tree in masters:
                if m in taken:
                    continue
                ext = np.abs(np.r_[mb[:3] - move - bx[:3], mb[3:] - move - bx[3:]]).max()
                if ext > 1e-2 * scale:
                    continue
                dist = tree.query(pts, distance_upper_bound=best_d)[0].max()
                if dist < best_d:
                    best, best_d = m, dist
            if best is None or best_d > 1e-2 * scale + step:
                bb = [round(v, 2) for v in bx]
                raise RuntimeError(
                    f"no periodic partner for surface {tag} on side {lo} (box {bb}, "
                    f"outline {best_d:.3g} off). The geometry of the two sides differs "
                    "there; a different section spacing or gap usually avoids it."
                )
            taken.add(best)
            t = np.eye(4)
            t[axis, 3] = -shift  # master (far side) to slave (near side)
            gmsh.model.mesh.setPeriodic(2, [tag], [best], t.ravel().tolist())
            slaves.append((tag, axis))
    return slaves


def _outline(gmsh, tag: int, step: float) -> np.ndarray:
    """Points on the boundary curves of surface ``tag``, about ``step`` apart."""
    out = []
    for _, curve in gmsh.model.getBoundary([(2, tag)], oriented=False):
        curve = abs(curve)
        lo, hi = gmsh.model.getParametrizationBounds(1, curve)
        u = np.linspace(lo[0], hi[0], 65)
        p = np.reshape(gmsh.model.getValue(1, curve, u), (-1, 3))
        length = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        n = int(min(max(65, np.ceil(2 * length / step) + 1), 20001))
        if n > 65:
            u = np.linspace(lo[0], hi[0], n)
            p = np.reshape(gmsh.model.getValue(1, curve, u), (-1, 3))
        out.append(p)
    return np.vstack(out) if out else np.zeros((0, 3))


def _volumes(p: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Signed volumes of tetrahedra (their first four nodes)."""
    a = p[cells[:, 0]]
    return (
        np.einsum("ij,ij->i", np.cross(p[cells[:, 1]] - a, p[cells[:, 2]] - a), p[cells[:, 3]] - a)
        / 6.0
    )
