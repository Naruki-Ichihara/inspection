"""Axis permutations and flips of a volume.

An :class:`AxisTransform` turns a volume ``source[z, y, x]`` into
``flip(transpose(source, order), flip)``: the axes are first reordered as in
:func:`numpy.transpose`, then the flagged axes of the result are reversed. Swapping and
flipping axes covers every 90 degree rotation.

The readers in :mod:`inspection.io` take a transform and write each slice straight into
its place in the transformed volume, so a volume is reoriented while it is read, with no
second copy in memory.

Examples
--------
>>> import numpy as np
>>> from inspection.volume import AxisTransform
>>> v = np.arange(24).reshape(2, 3, 4)
>>> t = AxisTransform.swap(0, 1)          # z <-> y
>>> t.apply(v).shape
(3, 2, 4)
>>> t.shape(v.shape)
(3, 2, 4)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["AxisTransform"]

_NAMES = "zyx"


@dataclass(frozen=True)
class AxisTransform:
    """Reorder, then reverse, the axes of a volume."""

    order: tuple[int, int, int] = (0, 1, 2)
    """Source axis that becomes each new axis, as the ``axes`` of :func:`numpy.transpose`."""
    flip: tuple[bool, bool, bool] = (False, False, False)
    """Whether each new axis is reversed (after reordering)."""

    def __post_init__(self):
        order = tuple(int(a) for a in self.order)
        flip = tuple(bool(f) for f in self.flip)
        if sorted(order) != [0, 1, 2] or len(flip) != 3:
            raise ValueError(f"invalid transform: order {self.order}, flip {self.flip}")
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "flip", flip)

    # --- building ---------------------------------------------------------------------

    @classmethod
    def swap(cls, a: int, b: int) -> AxisTransform:
        """Exchange axes ``a`` and ``b`` (0 = z, 1 = y, 2 = x)."""
        order = [0, 1, 2]
        order[a], order[b] = order[b], order[a]
        return cls(tuple(order))

    @classmethod
    def flipped(cls, axis: int) -> AxisTransform:
        """Reverse one axis."""
        flip = [False, False, False]
        flip[axis] = True
        return cls(flip=tuple(flip))

    def then(self, other: AxisTransform) -> AxisTransform:
        """This transform followed by ``other``, as one transform.

        ``self.then(other).apply(v)`` equals ``other.apply(self.apply(v))``.
        """
        order = tuple(self.order[a] for a in other.order)
        flip = tuple(self.flip[a] != other.flip[i] for i, a in enumerate(other.order))
        return AxisTransform(order, flip)

    @property
    def is_identity(self) -> bool:
        return self.order == (0, 1, 2) and not any(self.flip)

    # --- applying ---------------------------------------------------------------------

    def shape(self, source_shape: tuple[int, int, int]) -> tuple[int, int, int]:
        """Shape of the transformed volume."""
        return tuple(int(source_shape[a]) for a in self.order)

    def spacing(self, source_spacing: tuple[float, float, float]) -> tuple[float, ...]:
        """Voxel size of the transformed volume; flips do not change it."""
        return tuple(float(source_spacing[a]) for a in self.order)

    def apply(self, volume: np.ndarray) -> np.ndarray:
        """The transformed volume, as a view of ``volume`` (no copy)."""
        out = np.transpose(volume, self.order)
        axes = [i for i, f in enumerate(self.flip) if f]
        return np.flip(out, axis=axes) if axes else out

    def place(self, out: np.ndarray, index: int, image: np.ndarray) -> None:
        """Write slice ``index`` of the source, an image ``(y, x)``, into ``out``.

        ``out`` has the transformed shape; filling it with every source slice gives
        ``self.apply(source)``.
        """
        where: list = [slice(None)] * 3
        rest = []  # new axes fed by the image's (y, x), in new-axis order
        for new, src in enumerate(self.order):
            if src == 0:
                where[new] = out.shape[new] - 1 - index if self.flip[new] else index
            else:
                rest.append(new)
                if self.flip[new]:
                    where[new] = slice(None, None, -1)
        # the image's axes are source y (1) then x (2); put them in new-axis order
        if self.order[rest[0]] == 2:
            image = image.T
        out[tuple(where)] = image

    def describe(self) -> str:
        """For example ``"z←y, y←z, x←−x"``: where each new axis comes from."""
        parts = []
        for new, src in enumerate(self.order):
            sign = "−" if self.flip[new] else ""
            parts.append(f"{_NAMES[new]}←{sign}{_NAMES[src]}")
        return ", ".join(parts)
