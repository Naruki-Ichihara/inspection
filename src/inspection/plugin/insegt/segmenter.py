"""Slice-by-slice interactive segmentation of a stack.

A :class:`Segmenter` holds a stack of 2D slices ``(n, H, W)`` with a mask: ``(H, W)`` shared
by all slices (the cross-section of a region of interest sliced along its axis) or
``(n, H, W)``, one per slice (a region sliced along another axis). On construction it
learns the feature normalisation and the k-means tree from pixels sampled in the mask of a
few evenly spaced slices. Annotating slices (:meth:`Segmenter.annotate`) builds the dictionary; any
slice can then be segmented (:meth:`Segmenter.segment`, :meth:`Segmenter.segment_all`).
Annotated slices of other stacks (other regions of the same volume) can add to the
dictionary too (:meth:`Segmenter.set_examples`): they are assigned through this
segmenter's features and tree, so their labels carry by what the pixels look like.

Labels are ``uint8``: 0 is unlabelled (in an annotation) or unassigned (in a result: outside
the mask, or no evidence for any class), ``1 ... n_classes`` the classes.

Examples
--------
>>> import numpy as np
>>> from inspection.plugin.insegt.segmenter import Segmenter, Settings
>>> rng = np.random.default_rng(0)
>>> stack = rng.normal(0.0, 0.05, (3, 40, 40))
>>> stack[:, :, 20:] += 1.0                       # bright right half
>>> seg = Segmenter(stack, n_classes=2, settings=Settings(sigmas=(1.0,), layers=2))
>>> labels = np.zeros((40, 40), np.uint8)
>>> labels[18:22, 5], labels[18:22, 35] = 1, 2    # two short strokes
>>> seg.annotate(0, labels)
>>> out = seg.segment(2)
>>> int(out[20, 2]), int(out[20, 37])
(1, 2)
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from inspection.roi import Roi

from .features import gaussian_features, n_features
from .kmtree import KMeansTree, build_tree
from .propagation import Dictionary

__all__ = ["Segmenter", "Settings", "from_roi"]

_CACHE = 8  # assignments of unannotated slices kept


@dataclass(frozen=True, slots=True)
class Settings:
    """Features, tree and propagation."""

    sigmas: tuple[float, ...] = (1.0, 2.0, 4.0)
    """Scales of the Gaussian derivative features [pixels]."""
    branching: int = 5
    """Children per node of the k-means tree."""
    layers: int = 4
    """Depth of the k-means tree (up to ``branching**layers`` dictionary leaves)."""
    patch_size: int = 9
    """Side of the propagation patch [pixels], odd."""
    training_samples: int = 30000
    """Pixels sampled to build the tree (all of them if fewer)."""
    training_slices: int = 5
    """Evenly spaced slices the samples are drawn from."""
    iterations: int = 10
    """Lloyd iterations per split of the tree."""
    seed: int | None = 0
    """Seed of the sampling and the k-means initialisation."""
    workers: int = 1
    """Features computed concurrently (threads); the result is the same either way."""


class Segmenter:
    """Interactive segmentation of a stack of slices.

    Parameters
    ----------
    stack : ndarray, shape (n, H, W)
        Grey values, any real dtype (not copied).
    n_classes : int
        Number of classes, 1 ... 255.
    mask : ndarray, shape (H, W) or (n, H, W), bool, optional
        Pixels taking part: the same in every slice, or one mask per slice; default all.
        Slices whose mask is empty take no part (their labels are all 0).
    settings : Settings
    """

    def __init__(
        self,
        stack: np.ndarray,
        n_classes: int,
        mask: np.ndarray | None = None,
        settings: Settings = Settings(),
    ):
        if stack.ndim != 3 or min(stack.shape) == 0:
            raise ValueError(f"stack must be a non-empty (n, H, W) array, got {stack.shape}")
        if not 1 <= n_classes <= 255:
            raise ValueError(f"n_classes must be in 1 ... 255, got {n_classes}")
        if mask is None:
            mask = np.ones(stack.shape[1:], dtype=bool)
        mask = np.asarray(mask, dtype=bool)
        if mask.shape not in (stack.shape, stack.shape[1:]):
            raise ValueError(
                f"mask {mask.shape} must match the slices {stack.shape[1:]} or the stack"
            )
        if mask.ndim == 2:
            self._used = np.full(stack.shape[0], mask.any())
        else:
            self._used = mask.reshape(mask.shape[0], -1).any(axis=1)
        if not self._used.any():
            raise ValueError("the mask is empty")
        self.stack = stack
        self.masks = np.broadcast_to(mask, stack.shape)
        """The mask of every slice, ``(n, H, W)`` (a read-only view)."""
        self.n_classes = n_classes
        self.settings = settings
        self.mean, self.std, self.tree = self._train()
        self.dictionary = Dictionary(self.tree.n_nodes, settings.patch_size, n_classes)
        self._annotations: dict[int, np.ndarray] = {}
        self._pinned: dict[int, np.ndarray] = {}  # assignments of the annotated slices
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._examples: list[tuple[np.ndarray, np.ndarray]] = []  # (assignment, labels)
        self._example_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # id: (grey, a)

    # --- training -----------------------------------------------------------------------

    def _train(self) -> tuple[np.ndarray, np.ndarray, KMeansTree]:
        s = self.settings
        rng = np.random.default_rng(s.seed)
        used = np.flatnonzero(self._used)  # slices with pixels in the mask
        m = min(s.training_slices, used.size)
        slices = used[np.unique(np.linspace(0, used.size - 1, m).round().astype(int))]
        per_slice = -(-s.training_samples // slices.size)
        samples = []
        for i in slices:
            inside = np.flatnonzero(self.masks[i])
            f = gaussian_features(self.stack[i], s.sigmas, s.workers).reshape(
                -1, n_features(s.sigmas)
            )
            take = inside if inside.size <= per_slice else rng.choice(inside, per_slice, False)
            samples.append(f[np.sort(take)])
        x = np.concatenate(samples)
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std[std == 0] = 1.0
        tree = build_tree((x - mean) / std, s.branching, s.layers, s.iterations, rng)
        return mean.astype(np.float32), std.astype(np.float32), tree

    @property
    def n_slices(self) -> int:
        return self.stack.shape[0]

    def features(self, i: int) -> np.ndarray:
        """Normalised features of slice ``i``, shape ``(H, W, F)``."""
        f = gaussian_features(self.stack[i], self.settings.sigmas, self.settings.workers)
        f -= self.mean
        f /= self.std
        return f

    def assignment(self, i: int) -> np.ndarray:
        """Leaf of every pixel of slice ``i``; -1 outside the mask. Cached."""
        i = self._index(i)
        if i in self._pinned:
            return self._pinned[i]
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        a = self._assign(i)
        self._cache[i] = a
        if len(self._cache) > _CACHE:
            self._cache.popitem(last=False)
        return a

    def _assign(self, i: int) -> np.ndarray:
        return self._assign_image(self.stack[i], self.masks[i]) if self._used[i] else (
            np.full(self.masks[i].shape, -1, dtype=np.int32)
        )

    def _assign_image(self, grey: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Leaf of every pixel of ``grey`` in ``mask``; -1 outside."""
        a = np.full(mask.shape, -1, dtype=np.int32)
        if mask.any():
            f = gaussian_features(grey, self.settings.sigmas, self.settings.workers)
            f -= self.mean
            f /= self.std
            a[mask] = self.tree.assign(f[mask])
        return a

    # --- annotation ---------------------------------------------------------------------

    @property
    def annotated(self) -> list[int]:
        """Indices of the annotated slices."""
        return sorted(self._annotations)

    def annotation(self, i: int) -> np.ndarray:
        """The annotation of slice ``i`` (zeros if none), a copy."""
        i = self._index(i)
        if i in self._annotations:
            return self._annotations[i].copy()
        return np.zeros(self.stack.shape[1:], dtype=np.uint8)

    def annotate(self, i: int, labels: np.ndarray) -> None:
        """Set the annotation of slice ``i`` and rebuild the dictionary.

        ``labels`` is ``(H, W)`` with 0 unlabelled and ``1 ... n_classes`` the classes;
        labels outside the mask are ignored. All zero removes the annotation.
        """
        self._store(self._index(i), labels)
        self._rebuild()

    def set_annotations(
        self, annotations: Mapping[int, np.ndarray], n_classes: int | None = None
    ) -> None:
        """Replace every annotation, optionally changing the number of classes.

        ``annotations`` maps slice indices to label images as in :meth:`annotate`; slices
        not in it lose their annotation. The dictionary is rebuilt once.
        """
        if n_classes is not None:
            if not 1 <= n_classes <= 255:
                raise ValueError(f"n_classes must be in 1 ... 255, got {n_classes}")
            n_old = self.n_classes
            self.n_classes = n_classes
            try:
                checked = {
                    self._index(i): self._checked(self._index(i), lab)
                    for i, lab in annotations.items()
                }
            except (ValueError, IndexError):
                self.n_classes = n_old
                raise
            self.dictionary = Dictionary(self.tree.n_nodes, self.settings.patch_size, n_classes)
            self._examples = []  # their labels follow the old classes: give them again
        else:
            checked = {
                self._index(i): self._checked(self._index(i), lab) for i, lab in annotations.items()
            }
        for i in list(self._annotations):
            if i not in checked:
                self._store(i, np.zeros(self.stack.shape[1:], np.uint8))
        for i, lab in checked.items():
            self._store(i, lab)
        self._rebuild()

    def _checked(self, i: int, labels: np.ndarray) -> np.ndarray:
        lab = np.asarray(labels)
        if lab.shape != self.stack.shape[1:]:
            raise ValueError(f"labels {lab.shape} must match the slices {self.stack.shape[1:]}")
        if lab.min(initial=0) < 0 or lab.max(initial=0) > self.n_classes:
            raise ValueError(f"labels must be in 0 ... {self.n_classes}")
        return np.where(self.masks[i], lab, 0).astype(np.uint8)

    def _store(self, i: int, labels: np.ndarray) -> None:
        lab = self._checked(i, labels)
        if lab.any():
            self._pinned[i] = self.assignment(i)
            self._cache.pop(i, None)
            self._annotations[i] = lab
        else:
            self._annotations.pop(i, None)
            a = self._pinned.pop(i, None)
            if a is not None:
                self._cache[i] = a

    def set_examples(
        self, examples: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]
    ) -> None:
        """Annotated slices from elsewhere, learnt with this segmenter's own:
        ``(grey, mask, labels)`` each ``(h, w)`` of any size (grey values as in the stack,
        bool, uint8 in ``0 ... n_classes``). Replaces the examples given before; the dictionary is
        rebuilt once. The assignment of an image is kept while the same array is given
        again. Changing the number of classes (:meth:`set_annotations`) drops them.
        """
        checked = []
        for grey, mask, labels in examples:
            grey, mask, lab = np.asarray(grey), np.asarray(mask, bool), np.asarray(labels)
            if grey.ndim != 2 or mask.shape != grey.shape or lab.shape != grey.shape:
                raise ValueError("an example's grey values, mask and labels must be (h, w)")
            if lab.min(initial=0) < 0 or lab.max(initial=0) > self.n_classes:
                raise ValueError(f"labels must be in 0 ... {self.n_classes}")
            checked.append((grey, mask, np.where(mask, lab, 0).astype(np.uint8)))
        cache, self._example_cache = self._example_cache, {}
        self._examples = []
        for grey, mask, lab in checked:
            kept = cache.get(id(grey))
            if kept is not None and kept[0] is grey:
                a = kept[1]
            else:
                a = self._assign_image(grey, mask)
            self._example_cache[id(grey)] = (grey, a)
            if lab.any():
                self._examples.append((a, lab))
        self._rebuild()

    @property
    def n_examples(self) -> int:
        """Annotated slices from elsewhere taking part (:meth:`set_examples`)."""
        return len(self._examples)

    def _rebuild(self) -> None:
        self.dictionary.clear()
        for j, lab_j in self._annotations.items():
            self.dictionary.add(self._pinned[j], lab_j)
        for a, lab in self._examples:
            self.dictionary.add(a, lab)

    # --- results ------------------------------------------------------------------------

    def probabilities(self, i: int) -> np.ndarray:
        """Class probabilities of slice ``i``, shape ``(H, W, n_classes)``, float32.

        Sums to 1 over the classes where there is evidence, 0 elsewhere.
        """
        return self.dictionary.probabilities(self.assignment(i)).astype(np.float32)

    def segment(self, i: int) -> np.ndarray:
        """Labels of slice ``i``, ``(H, W)`` uint8: the most probable class, 0 where none."""
        return _labels(self.probabilities(i))

    def segment_all(
        self,
        progress: Callable[[int, int], None] | None = None,
        probability_of: int | Sequence[int] | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Labels of every slice, ``(n, H, W)`` uint8.

        ``progress(done, total)`` is called after each slice; an exception raised in it
        stops the run. With ``probability_of`` (a class ``1 ... n_classes``, or several),
        the probability of that class (the sum over the classes) is returned too, as
        ``(n, H, W)`` uint8 scaled to ``0 ... 255``: ``(labels, probability)``.
        """
        if probability_of is not None:
            which = np.atleast_1d(np.asarray(probability_of, dtype=np.int64))
            if which.size == 0 or which.min() < 1 or which.max() > self.n_classes:
                raise ValueError(f"probability_of must be in 1 ... {self.n_classes}")
            which = np.unique(which) - 1
        out = np.zeros(self.stack.shape, dtype=np.uint8)
        prob = None if probability_of is None else np.zeros(self.stack.shape, np.uint8)
        n = self.n_slices
        for i in range(n):
            a = self._pinned.get(i)
            if a is None:  # not through the cache: a full run would only flush it
                a = self._assign(i)
            p = self.dictionary.probabilities(a)
            out[i] = _labels(p)
            if prob is not None:
                q = np.clip(p[..., which].sum(axis=-1), 0.0, 1.0)
                prob[i] = np.round(q * 255.0).astype(np.uint8)
            if progress is not None:
                progress(i + 1, n)
        return out if prob is None else (out, prob)

    def _index(self, i: int) -> int:
        i = int(i)
        if not 0 <= i < self.n_slices:
            raise IndexError(f"slice {i} out of range 0 ... {self.n_slices - 1}")
        return i


def _labels(prob: np.ndarray) -> np.ndarray:
    out = (np.argmax(prob, axis=-1) + 1).astype(np.uint8)
    out[prob.max(axis=-1) <= 0.0] = 0
    return out


def from_roi(
    volume: np.ndarray,
    roi: Roi,
    n_classes: int,
    settings: Settings = Settings(),
    axis: int | None = None,
) -> Segmenter:
    """A segmenter on a region of interest, slicing it normal to ``axis``.

    The stack is a view of the region's bounding box with the slicing axis moved first
    (``np.moveaxis(sub, axis, 0)``). Along the region's own axis (the default) the mask is
    its cross-section, the same in every slice; along another axis it is the region's mask
    slice by slice. Put a result back in volume order with ``np.moveaxis(labels, 0, axis)``
    at ``roi.bounds(volume.shape)``.
    """
    stack, mask = roi.slices(volume, axis)
    return Segmenter(stack, n_classes, mask, settings)
