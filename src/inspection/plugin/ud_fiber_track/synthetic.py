"""Synthetic CT-like volumes of unidirectional fibres, with their true centre lines.

A volume is built in four steps:

1. **Packing**: fibre centres in the middle slice, from a triangular lattice of the spacing
   that gives the volume fraction ``vf``, shaken by hard-disk Monte Carlo moves (no two
   closer than ``diameter + gap``) until the order is gone. The packing covers the slice
   and a margin beyond it, so fibres are cut by the sides as in a region cropped from a
   larger scan.
2. **Flow**: each fibre is displaced laterally along z by a smooth field: a tilted
   cluster (``cluster_tilt`` px per slice in the middle of the slice) and opposite flows
   along the sides (``edge_flow`` px over the whole height: the left side moving down, the
   right side up, the top side right and the bottom side left), plus a slight waviness of
   its own (``waviness`` px). Fibres the flow brings too close are moved apart, section by
   section, smoothly along z.
3. **Rendering**: each slice is drawn at twice the resolution, the fibres bright with a
   slightly darker rim on a dark matrix, averaged down, blurred (``blur``) and given
   Gaussian noise (``noise``).
4. **Truth**: the centre lines ``(slice, row, column)`` (slice ``k`` at ``k + 0.5``, as
   :mod:`.tracking` writes them) and a label volume of the fibres.

Examples
--------
>>> from inspection.plugin.ud_fiber_track.synthetic import synthetic_ud
>>> s = synthetic_ud(shape=(20, 40, 40), seed=1)
>>> s.volume.shape, s.volume.dtype.name, s.count > 5
((20, 40, 40), 'uint8', True)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

__all__ = ["SyntheticUD", "synthetic_ud"]


@dataclass
class SyntheticUD:
    """A synthetic volume and its truth."""

    volume: np.ndarray
    """``(n, H, W)`` uint8 grey values."""
    centres: np.ndarray
    """``(P, 3)`` true centre points ``(slice, row, column)``, one per slice per fibre."""
    offsets: np.ndarray
    """Line ``i`` is ``centres[offsets[i]:offsets[i + 1]]``."""
    labels: np.ndarray
    """``(n, H, W)`` int32: fibre ``i + 1`` where it is, 0 in the matrix."""
    diameter: float
    params: dict = field(default_factory=dict)

    @property
    def count(self) -> int:
        return len(self.offsets) - 1

    def save(self, folder: str | Path, prefix: str = "slice") -> Path:
        """Write the slices as TIFF (``<prefix>_0000.tif`` ...) and the truth as
        ``truth.npz`` (``centres``, ``offsets``, ``labels``, ``diameter``, ``params``)."""
        import json

        from PIL import Image

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for k, img in enumerate(self.volume):
            Image.fromarray(img).save(folder / f"{prefix}_{k:04d}.tif")
        np.savez_compressed(
            folder / "truth.npz",
            centres=self.centres,
            offsets=self.offsets,
            labels=self.labels,
            diameter=np.array(self.diameter),
            params=np.array(json.dumps(self.params)),
        )
        return folder


def _packing(width, height, margin, diameter, gap, vf, rng, sweeps):
    """Hard-disk centres ``(F, 2)`` (row, column) over the slice and a margin around it."""
    spacing = diameter * np.sqrt(np.pi / (2 * np.sqrt(3) * vf))
    lo, hi_y, hi_x = -margin, height + margin, width + margin
    rows = np.arange(lo, hi_y, spacing * np.sqrt(3) / 2)
    pts = []
    for i, r in enumerate(rows):
        cols = np.arange(lo + (spacing / 2 if i % 2 else 0.0), hi_x, spacing)
        pts.extend((r, c) for c in cols)
    p = np.array(pts, float)
    p += rng.uniform(-0.05, 0.05, p.shape) * diameter
    least = diameter + gap
    step = 0.4 * (spacing - least) + 0.05 * diameter
    for _ in range(sweeps):
        tree = cKDTree(p)
        for i in rng.permutation(len(p)):
            trial = p[i] + rng.uniform(-step, step, 2)
            if not (lo <= trial[0] <= hi_y and lo <= trial[1] <= hi_x):
                continue
            # neighbours from the sweep's start (a move is less than ``least``), checked at
            # their current positions
            near = [j for j in tree.query_ball_point(trial, 2 * least) if j != i]
            if not near or np.hypot(*(p[near] - trial).T).min() >= least:
                p[i] = trial
    return p


def _flow(p, z, width, height, diameter, cluster_tilt, edge_flow, n):
    """Lateral displacement ``(F, Z, 2)`` from the middle slice of fibres at ``p``."""
    zr = (z - n / 2.0)[None, :]  # slices from the middle
    row, col = p[:, 0][:, None], p[:, 1][:, None]
    d = diameter
    # a tilted cluster in the middle, a little below and left of the centre
    cy, cx = 0.6 * height, 0.45 * width
    bump = np.exp(-(((row - cy) / (2.5 * d)) ** 2 + ((col - cx) / (1.6 * d)) ** 2) / 2)
    angle = np.radians(70.0)
    u_row = cluster_tilt * bump * np.sin(angle) * zr
    u_col = cluster_tilt * bump * np.cos(angle) * zr
    # opposite flows along the sides, fading over two diameters
    s = edge_flow / n  # px per slice
    w_left = np.exp(-np.maximum(col, 0) / (2 * d))
    w_right = np.exp(-np.maximum(width - col, 0) / (2 * d))
    w_top = np.exp(-np.maximum(row, 0) / (2 * d))
    w_bottom = np.exp(-np.maximum(height - row, 0) / (2 * d))
    u_row = u_row + s * (w_left - w_right) * zr
    u_col = u_col + s * (w_top - w_bottom) * zr
    return np.stack([u_row, u_col], axis=-1)


def synthetic_ud(
    shape: tuple[int, int, int] = (150, 150, 150),
    diameter: float = 10.0,
    vf: float = 0.55,
    gap: float = 0.5,
    cluster_tilt: float = 0.08,
    edge_flow: float = 4.0,
    waviness: float = 0.4,
    blur: float = 1.0,
    noise: float = 10.0,
    sweeps: int = 60,
    seed: int = 0,
) -> SyntheticUD:
    """A synthetic volume of UD fibres along z, CT-like, and its true centre lines.

    Parameters
    ----------
    shape
        ``(n, H, W)`` voxels.
    diameter
        Fibre diameter [px].
    vf
        Fibre volume fraction of the packing (the lattice it starts from).
    gap
        Least matrix between two fibres [px].
    cluster_tilt
        Lateral shift per slice at the middle of the tilted cluster [px/slice].
    edge_flow
        Lateral shift along the sides over the whole height [px]: the left and right
        sides move opposite ways along y, the top and bottom along x.
    waviness
        Amplitude of each fibre's own waviness [px].
    blur
        Gaussian blur of the rendered slices [px].
    noise
        Standard deviation of the Gaussian noise [grey levels].
    sweeps
        Monte Carlo sweeps shaking the lattice.
    seed
        Random seed: the same seed gives the same volume.
    """
    from .mesh import _shift_apart

    rng = np.random.default_rng(seed)
    n, h, w = shape
    d = float(diameter)
    margin = 1.5 * d
    p = _packing(float(w), float(h), margin, d, gap, vf, rng, sweeps)
    # the lines at sections every half diameter, then at every slice
    zs = np.linspace(0.0, float(n), max(3, int(np.ceil(n / (0.5 * d))) + 1))
    disp = _flow(p, zs, float(w), float(h), d, cluster_tilt, edge_flow, float(n))
    phase = rng.uniform(0, 2 * np.pi, (len(p), 2))
    period = rng.uniform(2.0, 4.0, (len(p), 1)) * d * 3
    wav = waviness * np.stack(
        [np.sin(2 * np.pi * zs[None] / period + phase[:, :1]),
         np.sin(2 * np.pi * zs[None] / period + phase[:, 1:])], axis=-1)  # fmt: skip
    wav -= wav[:, [len(zs) // 2]]  # the middle slice is the packing
    lines = p[:, None, :] + disp + wav
    lines, _ = _shift_apart(lines, d, gap)  # what the flow brought too close
    k = np.arange(n) + 0.5
    rows = np.stack([np.interp(k, zs, ln[:, 0]) for ln in lines])
    cols = np.stack([np.interp(k, zs, ln[:, 1]) for ln in lines])
    # keep the fibres that show in the region somewhere
    r2 = d / 2
    shows = ((rows > -r2) & (rows < h + r2) & (cols > -r2) & (cols < w + r2)).any(axis=1)
    rows, cols = rows[shows], cols[shows]
    count = len(rows)
    # rendering, at twice the resolution
    up = 2
    yy, xx = (np.mgrid[0 : h * up, 0 : w * up] + 0.5) / up
    volume = np.empty(shape, np.uint8)
    labels = np.zeros(shape, np.int32)
    matrix, fibre, rim = 40.0, 200.0, 150.0
    for s in range(n):
        img = np.full(yy.shape, matrix)
        lab = np.zeros(yy.shape, np.int32)
        for i in range(count):
            cy, cx = rows[i, s], cols[i, s]
            if cy < -r2 or cy > h + r2 or cx < -r2 or cx > w + r2:
                continue
            y0, y1 = max(0, int((cy - r2 - 1) * up)), min(h * up, int((cy + r2 + 1) * up) + 1)
            x0, x1 = max(0, int((cx - r2 - 1) * up)), min(w * up, int((cx + r2 + 1) * up) + 1)
            if y0 >= y1 or x0 >= x1:
                continue
            rr = np.hypot(yy[y0:y1, x0:x1] - cy, xx[y0:y1, x0:x1] - cx) / r2
            inside = rr <= 1.0
            grey = fibre - (fibre - rim) * rr**4  # a bright core, a darker rim
            img[y0:y1, x0:x1] = np.where(inside, grey, img[y0:y1, x0:x1])
            lab[y0:y1, x0:x1][inside] = i + 1
        small = img.reshape(h, up, w, up).mean(axis=(1, 3))
        if blur > 0:
            small = ndimage.gaussian_filter(small, blur)
        small = small + rng.normal(0.0, noise, small.shape)
        volume[s] = np.clip(np.round(small), 0, 255).astype(np.uint8)
        labels[s] = lab[up // 2 :: up, up // 2 :: up]
    centres = np.stack([np.tile(k, count), rows.ravel(), cols.ravel()], axis=1)
    offsets = np.arange(0, count * n + 1, n)
    params = {
        "shape": list(shape),
        "diameter": d,
        "vf": vf,
        "gap": gap,
        "cluster_tilt": cluster_tilt,
        "edge_flow": edge_flow,
        "waviness": waviness,
        "blur": blur,
        "noise": noise,
        "sweeps": sweeps,
        "seed": seed,
    }
    return SyntheticUD(volume, centres, offsets, labels, d, params)
