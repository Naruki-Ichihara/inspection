"""Propagation of labels through a dictionary of (leaf, patch offset) pairs.

Every pixel ``x`` is assigned to a leaf ``a(x)`` of the k-means tree. With a square patch of
side ``p = 2 s + 1``, pixel ``x`` links the dictionary entry ``(a(x), d)`` to the pixel
``x + d`` for every offset ``d`` in ``[-s, s]^2``. Pixels outside the mask take no part.

* Labels to dictionary: entry ``(k, d)`` holds the fraction of its linked pixels that carry
  each class (an unlabelled pixel counts as linked with no class),

  ``D[k, d, c] = #{x : a(x) = k, label(x + d) = c} / #{x : a(x) = k, x + d inside}``;

* dictionary to pixels: pixel ``y`` averages the entries linked to it,

  ``P[y, c] = mean over d of D[a(y - d), d, c]``,

  normalised over the classes to probabilities (all zero where no entry carries a label).

The dictionary is accumulated over any number of annotated slices (:meth:`Dictionary.add`)
and applies to any slice assigned with the same tree.
"""

from __future__ import annotations

import numba
import numpy as np

__all__ = ["Dictionary"]


@numba.njit(cache=True)
def _accumulate(assign, labels, s, sums, counts):
    h, w = assign.shape
    for i in range(h):
        for j in range(w):
            k = assign[i, j]
            if k < 0:
                continue
            for di in range(-s, s + 1):
                y = i + di
                if y < 0 or y >= h:
                    continue
                for dj in range(-s, s + 1):
                    x = j + dj
                    if x < 0 or x >= w or assign[y, x] < 0:
                        continue
                    counts[k, di + s, dj + s] += 1.0
                    c = labels[y, x]
                    if c > 0:
                        sums[k, di + s, dj + s, c - 1] += 1.0


@numba.njit(parallel=True, cache=True)
def _spread(assign, table, s, out):
    h, w = assign.shape
    n_classes = table.shape[3]
    for i in numba.prange(h):
        for j in range(w):
            if assign[i, j] < 0:
                continue
            n = 0
            for di in range(-s, s + 1):
                y = i - di
                if y < 0 or y >= h:
                    continue
                for dj in range(-s, s + 1):
                    x = j - dj
                    if x < 0 or x >= w:
                        continue
                    k = assign[y, x]
                    if k < 0:
                        continue
                    for c in range(n_classes):
                        out[i, j, c] += table[k, di + s, dj + s, c]
                    n += 1
            total = 0.0
            for c in range(n_classes):
                total += out[i, j, c]
            if n > 0 and total > 0.0:
                for c in range(n_classes):
                    out[i, j, c] /= total


class Dictionary:
    """Label statistics of the dictionary entries.

    Parameters
    ----------
    n_entries : int
        Number of leaves (node indices) the assignments can take.
    patch_size : int
        Side ``p`` of the patch, odd.
    n_classes : int
        Number of classes; labels are ``1 ... n_classes``, 0 is unlabelled.
    """

    def __init__(self, n_entries: int, patch_size: int, n_classes: int):
        if patch_size < 1 or patch_size % 2 == 0:
            raise ValueError(f"patch_size must be odd and positive, got {patch_size}")
        if n_classes < 1:
            raise ValueError(f"n_classes must be >= 1, got {n_classes}")
        self.patch_size = patch_size
        self.n_classes = n_classes
        p = patch_size
        self._sums = np.zeros((n_entries, p, p, n_classes))
        self._counts = np.zeros((n_entries, p, p))

    def clear(self) -> None:
        """Forget every annotation added."""
        self._sums[:] = 0.0
        self._counts[:] = 0.0

    def add(self, assignment: np.ndarray, labels: np.ndarray) -> None:
        """Add one annotated slice.

        Parameters
        ----------
        assignment : ndarray, shape (H, W), int
            Leaf of every pixel; negative outside the mask.
        labels : ndarray, shape (H, W), int
            0 unlabelled, ``1 ... n_classes`` the classes.
        """
        a = np.ascontiguousarray(assignment, dtype=np.int32)
        lab = np.ascontiguousarray(labels, dtype=np.int32)
        if a.shape != lab.shape or a.ndim != 2:
            raise ValueError(f"assignment {a.shape} and labels {lab.shape} must be equal 2D")
        if lab.min(initial=0) < 0 or lab.max(initial=0) > self.n_classes:
            raise ValueError(f"labels must be in 0 ... {self.n_classes}")
        _accumulate(a, lab, self.patch_size // 2, self._sums, self._counts)

    @property
    def table(self) -> np.ndarray:
        """``D[k, d_y, d_x, c]``, shape ``(n_entries, p, p, n_classes)``."""
        with np.errstate(invalid="ignore", divide="ignore"):
            d = self._sums / self._counts[..., None]
        return np.nan_to_num(d, nan=0.0)

    def probabilities(self, assignment: np.ndarray) -> np.ndarray:
        """Class probabilities of every pixel of a slice.

        Returns
        -------
        ndarray, shape (H, W, n_classes), float64
            Sums to 1 over the classes where any entry carries a label, 0 elsewhere
            (no evidence, or outside the mask).
        """
        a = np.ascontiguousarray(assignment, dtype=np.int32)
        out = np.zeros(a.shape + (self.n_classes,))
        _spread(a, self.table, self.patch_size // 2, out)
        return out
