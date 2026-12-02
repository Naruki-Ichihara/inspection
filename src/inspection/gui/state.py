"""What the viewer shows, independent of Qt.

The state holds the volume, its voxel size, the display window and the positions of the
three orthogonal slices. The widgets read it and change it through these methods only, so
the logic can be tested without a display.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from inspection.roi import Roi

__all__ = ["AXES", "ViewerState", "auto_window"]

AXES = ("z", "y", "x")
"""Array axes in order; a slice ``"z"`` is normal to z, i.e. one image of the stack."""

_SAMPLE = 1_000_000  # voxels used to estimate the display window


def auto_window(volume: np.ndarray, lower: float = 0.5, upper: float = 99.5) -> tuple[float, float]:
    """Display window from percentiles of the intensities.

    A strided subsample of about a million voxels is used, so the cost does not grow with
    the volume.

    Parameters
    ----------
    volume
        Grayscale volume.
    lower, upper
        Percentiles mapped to black and white.

    Returns
    -------
    tuple of float
        ``(low, high)`` with ``low < high``.
    """
    volume = np.asarray(volume)
    step = max(1, int(np.ceil((volume.size / _SAMPLE) ** (1.0 / volume.ndim))))
    sample = volume[(slice(None, None, step),) * volume.ndim]
    lo, hi = (float(v) for v in np.percentile(sample, [lower, upper]))
    if not hi > lo:  # flat or nearly flat volume
        lo, hi = float(sample.min()), float(sample.max())
        if not hi > lo:
            hi = lo + 1.0
    return lo, hi


@dataclass
class ViewerState:
    """Volume and display settings of the viewer."""

    volume: np.ndarray | None = None
    """Grayscale volume ``(z, y, x)``, in its native dtype; ``None`` before one is set."""
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Voxel size in array-axis order ``(z, y, x)``."""
    window: tuple[float, float] = (0.0, 1.0)
    """Intensities shown as black and white."""
    slices: list[int] = field(default_factory=lambda: [0, 0, 0])
    """Index of the slice normal to each axis, in order ``(z, y, x)``."""
    visible: list[bool] = field(default_factory=lambda: [True, True, True])
    """Whether each slice is drawn, in order ``(z, y, x)``."""
    rois: list[Roi] = field(default_factory=list)
    """Regions of interest, in voxel coordinates of the volume shown."""
    roi_visible: list[bool] = field(default_factory=list)
    """Whether each region is drawn."""
    selected_roi: int | None = None
    """Index of the region being edited."""
    roi_colors: list[str] = field(default_factory=list)
    """Colour of each region, ``"#rrggbb"``."""
    results: list = field(default_factory=list)
    """Analysis runs (:class:`inspection.gui.results.ResultLayer`), drawn in list order."""

    def clear_rois(self) -> None:
        """Forget every region (they are in voxels of the volume they were drawn on)."""
        self.rois, self.roi_visible, self.roi_colors = [], [], []
        self.selected_roi = None

    def clear_results(self) -> None:
        """Forget every analysis result (their maps are in voxels of the volume shown)."""
        self.results = []

    @property
    def shape(self) -> tuple[int, int, int] | None:
        return None if self.volume is None else self.volume.shape

    def set_volume(
        self, volume: np.ndarray, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> None:
        """Show a new volume: slices go to the centre, the window to the 0.5 to 99.5 percentiles.

        Raises
        ------
        ValueError
            If the volume is not 3D, is empty, or a spacing is not positive.
        """
        volume = np.asarray(volume)
        if volume.ndim != 3:
            raise ValueError(f"expected a volume (z, y, x), got shape {volume.shape}")
        if volume.size == 0:
            raise ValueError("the volume is empty")
        if volume.dtype == bool:
            volume = volume.view(np.uint8)
        spacing = tuple(float(s) for s in spacing)
        if len(spacing) != 3 or not all(s > 0 for s in spacing):
            raise ValueError(f"spacing must be three positive numbers, got {spacing}")
        self.volume = volume
        self.spacing = spacing
        self.window = auto_window(volume)
        self.slices = [n // 2 for n in volume.shape]

    def set_slice(self, axis: int, index: int) -> int:
        """Move the slice normal to ``axis`` (0 = z, 1 = y, 2 = x); returns the clamped index."""
        if self.volume is None:
            return 0
        index = int(np.clip(index, 0, self.volume.shape[axis] - 1))
        self.slices[axis] = index
        return index

    def set_window(self, low: float, high: float) -> None:
        """Set the display window; ``high`` must exceed ``low``."""
        if not high > low:
            raise ValueError(f"window high ({high}) must exceed low ({low})")
        self.window = (float(low), float(high))

    def plane(self, axis: int) -> np.ndarray:
        """The current slice normal to ``axis``, a 2D view into the volume.

        Axis 0 gives ``(y, x)``, axis 1 ``(z, x)``, axis 2 ``(z, y)``.
        """
        if self.volume is None:
            raise ValueError("no volume")
        index = [slice(None)] * 3
        index[axis] = self.slices[axis]
        return self.volume[tuple(index)]

    def extent(self) -> tuple[float, float, float]:
        """Physical size of the volume along ``(z, y, x)``."""
        if self.volume is None:
            return (0.0, 0.0, 0.0)
        return tuple(n * s for n, s in zip(self.volume.shape, self.spacing, strict=True))
