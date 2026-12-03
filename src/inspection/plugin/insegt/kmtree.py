"""A tree of k-means clusterings, for fast nearest-cluster assignment.

The training vectors are split into ``branching`` clusters by k-means, each cluster again
into ``branching``, down to ``layers`` levels: up to ``branching**layers`` leaves. A vector
is assigned by descending from the root to the nearest child at every level, which costs
``branching * layers`` distances instead of one per leaf.

The nodes are stored as a complete tree in heap order: node 0 is the root and the children
of node ``n`` are ``n * branching + 1 ... n * branching + branching``. A node with too few
training vectors (fewer than ``2 * branching``) is not split and stays a leaf. The node
index of the leaf is the assignment, so the indices are below :attr:`KMeansTree.n_nodes`
but not contiguous.

Examples
--------
>>> import numpy as np
>>> from inspection.plugin.insegt.kmtree import build_tree
>>> rng = np.random.default_rng(0)
>>> x = np.concatenate([rng.normal(0, 0.1, (50, 2)), rng.normal(5, 0.1, (50, 2))])
>>> tree = build_tree(x, branching=2, layers=1)
>>> a = tree.assign(x)
>>> bool((a[:50] == a[0]).all() and (a[50:] == a[50]).all() and a[0] != a[50])
True
"""

from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np

__all__ = ["KMeansTree", "build_tree"]


@dataclass(frozen=True, eq=False)
class KMeansTree:
    """A trained tree; build it with :func:`build_tree`."""

    branching: int
    layers: int
    centers: np.ndarray
    """Shape ``(n_nodes, F)``, float32: the centre of every node (NaN where unused; the
    root's centre is never used)."""
    split: np.ndarray
    """Shape ``(n_nodes,)``, bool: True where the node has children."""

    @property
    def n_nodes(self) -> int:
        return self.split.size

    @property
    def n_features(self) -> int:
        return self.centers.shape[1]

    def assign(self, vectors: np.ndarray) -> np.ndarray:
        """The leaf of every vector.

        Parameters
        ----------
        vectors : ndarray, shape (..., F)

        Returns
        -------
        ndarray, shape (...), int32
        """
        v = np.ascontiguousarray(vectors, dtype=np.float32)
        if v.shape[-1] != self.n_features:
            raise ValueError(f"expected {self.n_features} features, got {v.shape[-1]}")
        flat = v.reshape(-1, self.n_features)
        out = np.empty(flat.shape[0], dtype=np.int32)
        _descend(flat, self.centers, self.split, self.branching, out)
        return out.reshape(v.shape[:-1])


@numba.njit(parallel=True, cache=True)
def _descend(vectors, centers, split, branching, out):
    n, f = vectors.shape
    for p in numba.prange(n):
        node = 0
        while split[node]:
            first = node * branching + 1
            best, best_d = first, np.inf
            for c in range(first, first + branching):
                d = 0.0
                for k in range(f):
                    t = vectors[p, k] - centers[c, k]
                    d += t * t
                if d < best_d:
                    best, best_d = c, d
            node = best
        out[p] = node


def _kmeans(x: np.ndarray, k: int, iterations: int, rng: np.random.Generator):
    """Lloyd's k-means from k distinct random vectors; an emptied cluster keeps its centre."""
    centers = x[rng.choice(x.shape[0], k, replace=False)].astype(np.float64)
    x2 = np.einsum("ij,ij->i", x, x)[:, None]

    def nearest(c):
        return np.argmin(x2 - 2.0 * x @ c.T + np.einsum("ij,ij->i", c, c)[None, :], axis=1)

    for _ in range(iterations):
        label = nearest(centers)
        counts = np.bincount(label, minlength=k)
        sums = np.zeros_like(centers)
        np.add.at(sums, label, x)
        moved = counts > 0
        new = centers.copy()
        new[moved] = sums[moved] / counts[moved, None]
        if np.array_equal(new, centers):
            break
        centers = new
    return centers, nearest(centers)


def build_tree(
    vectors: np.ndarray,
    branching: int = 5,
    layers: int = 4,
    iterations: int = 10,
    seed: int | np.random.Generator | None = 0,
) -> KMeansTree:
    """Cluster training vectors into a k-means tree.

    Parameters
    ----------
    vectors : ndarray, shape (N, F)
        Training vectors.
    branching : int
        Children per node, >= 2.
    layers : int
        Depth of the tree, >= 1.
    iterations : int
        Lloyd iterations per split (stops early once converged).
    seed : int, Generator or None
        Seed (or generator) of the random initialisation.

    Returns
    -------
    KMeansTree
    """
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"vectors must be (N, F) with N > 0, got shape {x.shape}")
    if branching < 2 or layers < 1:
        raise ValueError("branching must be >= 2 and layers >= 1")
    rng = np.random.default_rng(seed)
    n_nodes = sum(branching**level for level in range(layers + 1))
    centers = np.full((n_nodes, x.shape[1]), np.nan, dtype=np.float32)
    split = np.zeros(n_nodes, dtype=bool)
    todo = [(0, 0, np.arange(x.shape[0]))]
    while todo:
        node, depth, members = todo.pop()
        if depth == layers or members.size < 2 * branching:
            continue
        c, label = _kmeans(x[members], branching, iterations, rng)
        split[node] = True
        for j in range(branching):
            child = node * branching + 1 + j
            centers[child] = c[j]
            todo.append((child, depth + 1, members[label == j]))
    return KMeansTree(branching, layers, centers, split)
