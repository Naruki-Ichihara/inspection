"""Histograms of orientation maps (no Qt), for the Data window.

Counting and normalising are separate, so the counts (the expensive part, one pass over
every voxel) can be cached and the normalisation switched for free. Each ``*_counts``
function takes the maps of one result (``float32``, NaN outside its region) and returns
``(edges, counts, total)``; :func:`normalise` then gives

* ``"density"``: integrates to 1 (1D: per degree, over the plotted range; 2D: per square
  degree; pole figure: per unit area of the projection disk, over every direction), so
  regions with different voxel counts compare directly;
* ``"count"``: voxels per bin;
* ``"percent"``: share of ``total`` per bin.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "KINDS",
    "available",
    "equal_area",
    "hist1d_counts",
    "hist2d_counts",
    "normalise",
    "pole_counts",
]

KINDS = {
    "hist1d": "Histogram",
    "tilt2d": "Tilt x vs tilt y (2D)",
    "rose": "Azimuth φ (rose)",
    "pole": "Pole figure (equal area)",
}
_NEEDS = {"tilt2d": ("tilt_x", "tilt_y"), "rose": ("phi",), "pole": ("theta", "phi")}


def available(kind: str, names) -> bool:
    """Whether a result with maps ``names`` can be drawn as ``kind``."""
    return all(n in names for n in _NEEDS.get(kind, ())) and bool(list(names))


def _finite(*arrays) -> list[np.ndarray]:
    ok = np.ones(arrays[0].shape, bool)
    for a in arrays:
        ok &= np.isfinite(a)
    return [a[ok] for a in arrays]


def normalise(counts: np.ndarray, cell, total: int, norm: str) -> np.ndarray:
    """Counts as ``"density"`` (per ``cell`` area), ``"count"`` or ``"percent"``."""
    if norm == "count" or total == 0:
        return counts.astype(np.float64)
    if norm == "percent":
        return 100.0 * counts / total
    return counts / (total * cell)


def hist1d_counts(values: np.ndarray, bins: int, value_range):
    """1D counts; ``total`` is the voxels inside the range."""
    (v,) = _finite(values)
    counts, edges = np.histogram(v, bins=bins, range=value_range)
    return edges, counts, int(counts.sum())


def hist2d_counts(tx: np.ndarray, ty: np.ndarray, bins: int, reach: float):
    """Counts of the tilts over ``[-reach, reach]²`` (``counts[x, y]``)."""
    x, y = _finite(tx, ty)
    counts, edges, _ = np.histogram2d(x, y, bins=bins, range=[[-reach, reach], [-reach, reach]])
    return edges, counts, int(counts.sum())


def equal_area(theta: np.ndarray, phi: np.ndarray, theta_max: float = 90.0):
    """Lambert equal-area projection of directions about ``z``, scaled so ``theta_max``
    lands on the unit circle.

    Returns ``(u, w)``: ``u`` along ``+x``, ``w`` along ``+y`` (so with ``w`` drawn
    downwards the figure has the orientation of a z slice).
    """
    t, p = np.radians(theta), np.radians(phi)
    r = np.sin(t / 2.0) / np.sin(np.radians(theta_max) / 2.0)
    return r * np.cos(p), r * np.sin(p)


def pole_counts(theta: np.ndarray, phi: np.ndarray, bins: int, theta_max: float = 90.0):
    """Counts of directions on the equal-area disk (``counts[u, w]``).

    Directions with ``theta > theta_max`` fall outside the disk: left out of the bins but
    kept in ``total``, so densities stay comparable between ``theta_max``.
    """
    t, p = _finite(theta, phi)
    u, w = equal_area(t, p, theta_max)
    inside = u**2 + w**2 <= 1.0
    counts, edges, _ = np.histogram2d(u[inside], w[inside], bins=bins, range=[[-1, 1], [-1, 1]])
    return edges, counts, int(t.size)
