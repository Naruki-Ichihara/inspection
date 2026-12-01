"""Binarisation by Otsu's threshold.

Otsu's method picks the threshold that maximises the between-class variance of the
intensity histogram. The histogram follows :func:`skimage.filters.threshold_otsu`:
one bin per value for integer volumes, 256 bins spanning ``[min, max]`` for floating
point volumes, and the threshold is a bin centre. The class weights and means are
accumulated in double precision; scikit-image accumulates them in single precision, which
on large volumes (tens of millions of voxels) can pick a neighbouring bin; the result
here is then the exact optimum. Voxels ``> threshold`` form the
bright phase (fibres in a CT of a carbon/polymer composite), voxels ``< threshold`` the
dark phase (voids).

Examples
--------
>>> import numpy as np
>>> from inspection.segmentation import binarize, otsu_threshold
>>> vol = np.array([10, 11, 12, 200, 201, 202], dtype=np.uint8)
>>> t = otsu_threshold(vol)
>>> t
12.0
>>> binarize(vol, t).tolist()
[False, False, False, True, True, True]
"""

from __future__ import annotations

import numpy as np

__all__ = ["binarize", "otsu_threshold"]

_FLOAT_BINS = 256


def _histogram(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if np.issubdtype(values.dtype, np.integer):
        lo, hi = int(values.min()), int(values.max())
        counts = np.bincount((values.astype(np.int64) - lo).ravel(), minlength=hi - lo + 1)
        return counts.astype(np.float64), np.arange(lo, hi + 1, dtype=np.float64)
    lo, hi = values.min(), values.max()  # kept in the volume's dtype, as skimage does
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError("volume contains non-finite values")
    counts, edges = np.histogram(values, bins=_FLOAT_BINS, range=(lo, hi))
    return counts.astype(np.float64), (edges[:-1] + edges[1:]) / 2.0


def otsu_threshold(volume: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Otsu's threshold of a volume.

    Parameters
    ----------
    volume
        Grayscale array of any dimension (integer or floating point).
    mask
        Optional boolean array of ``volume``'s shape: only these voxels form the
        histogram, e.g. to leave out the air around a specimen.

    Returns
    -------
    float
        The threshold, a histogram bin centre. If all voxels share one value, that value.

    Raises
    ------
    ValueError
        If no voxel is selected, the mask shape differs, or a value is not finite.
    """
    volume = np.asarray(volume)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != volume.shape:
            raise ValueError(f"mask shape {mask.shape} != volume shape {volume.shape}")
        values = volume[mask]
    else:
        values = volume.ravel()
    if values.size == 0:
        raise ValueError("no voxels to threshold")
    first = values[0]
    if np.all(values == first):
        return float(first)

    counts, centers = _histogram(values)
    weight1 = np.cumsum(counts)
    weight2 = np.cumsum(counts[::-1])[::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean1 = np.cumsum(counts * centers) / weight1
        mean2 = (np.cumsum((counts * centers)[::-1]) / weight2[::-1])[::-1]
    variance12 = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    return float(centers[int(np.nanargmax(variance12))])


def binarize(volume: np.ndarray, threshold: float, dark: bool = False) -> np.ndarray:
    """Binary mask of one phase.

    Parameters
    ----------
    volume
        Grayscale array.
    threshold
        Intensity threshold, e.g. from :func:`otsu_threshold`.
    dark
        ``False``: the bright phase, ``volume > threshold`` (fibres).
        ``True``: the dark phase, ``volume < threshold`` (voids).

    Returns
    -------
    numpy.ndarray
        Boolean array of ``volume``'s shape.
    """
    volume = np.asarray(volume)
    return volume < threshold if dark else volume > threshold
