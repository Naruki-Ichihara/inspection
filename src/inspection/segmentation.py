"""Binarisation by Otsu's threshold, and splitting of touching objects by watershed.

Otsu's method picks the threshold that maximises the between-class variance of the
intensity histogram. The histogram follows :func:`skimage.filters.threshold_otsu`:
one bin per value for integer volumes, 256 bins spanning ``[min, max]`` for floating
point volumes, and the threshold is a bin centre. The class weights and means are
accumulated in double precision; scikit-image accumulates them in single precision, which
on large volumes (tens of millions of voxels) can pick a neighbouring bin; the result
here is then the exact optimum. Voxels ``> threshold`` form the
bright phase (fibres in a CT of a carbon/polymer composite), voxels ``< threshold`` the
dark phase (voids).

Touching objects of a binary slice (fibre cross-sections) are split in 2D
(:func:`split`, :func:`split_stack`): the Euclidean distance to the background is
flooded from its maxima (:func:`distance_markers`) by a marker-controlled watershed
(:func:`watershed`). Every object of the binary image keeps at least one label: nothing
is removed.

A probability map (e.g. of the fibre classes of a learnt segmentation) gives the
cross-sections directly (:func:`split_at_peaks`): one object at each of its peaks, with
no binary image first, so a faint object keeps its peak.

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

Two overlapping disks are split into two objects:

>>> from inspection.segmentation import split
>>> yy, xx = np.mgrid[:20, :32]
>>> two = ((yy - 10) ** 2 + (xx - 10) ** 2 < 49) | ((yy - 10) ** 2 + (xx - 21) ** 2 < 49)
>>> int(split(two, min_distance=3).max())
2
"""

from __future__ import annotations

from collections.abc import Callable

import numba
import numpy as np
from scipy import ndimage

__all__ = [
    "binarize",
    "distance_markers",
    "otsu_threshold",
    "probability_markers",
    "split",
    "split_at_peaks",
    "split_by_probability",
    "split_stack",
    "watershed",
]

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


# --- splitting touching objects -----------------------------------------------------------

_EIGHT = np.ones((3, 3), dtype=bool)


def distance_markers(distance: np.ndarray, min_distance: int = 3) -> np.ndarray:
    """Markers at the maxima of a distance map, one per group of nearby maxima.

    A pixel is a maximum when no pixel within ``min_distance`` (a square window) is
    larger and it is inside an object (``distance > 0``). Maxima at most about
    ``min_distance`` apart (a square distance; plateaus included) form one marker. Every
    connected object without a maximum gets one marker at its deepest pixel.

    Parameters
    ----------
    distance
        2D distance to the background (0 outside the objects).
    min_distance
        Smallest distance between two markers [pixels], >= 1.

    Returns
    -------
    numpy.ndarray
        ``int32`` markers ``1 ... n``, 0 elsewhere.
    """
    distance = np.asarray(distance, dtype=np.float64)
    if distance.ndim != 2:
        raise ValueError(f"distance must be 2D, got shape {distance.shape}")
    if min_distance < 1:
        raise ValueError(f"min_distance must be >= 1, got {min_distance}")
    size = 2 * int(min_distance) + 1
    inside = distance > 0
    objects, n_objects = ndimage.label(inside, structure=_EIGHT)
    peaks = inside & (distance == ndimage.maximum_filter(distance, size=size))
    # grow each maximum by half the distance: groups touch when <= min_distance apart;
    # maxima of different objects never share a marker
    grow = 2 * ((int(min_distance) - 1) // 2) + 1
    groups, _ = ndimage.label(ndimage.maximum_filter(peaks, size=grow), structure=_EIGHT)
    key = groups[peaks].astype(np.int64) * (n_objects + 1) + objects[peaks]
    _, ids = np.unique(key, return_inverse=True)  # labels 1 ... n
    markers = np.zeros(distance.shape, dtype=np.int32)
    markers[peaks] = ids.ravel() + 1
    return _complete(markers, distance, objects, n_objects)


def _complete(markers, distance, objects, n_objects):
    """Give every object without a marker one at its deepest pixel (in place)."""
    if n_objects:
        has = np.zeros(n_objects + 1, dtype=bool)
        has[objects[markers > 0]] = True
        missing = np.flatnonzero(~has[1:]) + 1
        if missing.size:
            deepest = ndimage.maximum_position(distance, objects, missing)
            n = int(markers.max())
            for k, pos in enumerate(deepest, start=1):
                markers[pos] = n + k
    return markers


def probability_markers(
    probability: np.ndarray,
    min_distance: int = 3,
    threshold: float = 0.3,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Markers at the maxima of a probability map, e.g. of a "fibre centre" class.

    A pixel is a maximum when it is at least ``threshold`` and no pixel within
    ``min_distance`` (a square window) is larger; maxima of one connected group (after
    growing each by half of ``min_distance``) form one marker. Only pixels of ``mask`` are
    considered.

    Returns
    -------
    numpy.ndarray
        ``int32`` markers ``1 ... n``, 0 elsewhere.
    """
    p = np.asarray(probability, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"probability must be 2D, got shape {p.shape}")
    if min_distance < 1:
        raise ValueError(f"min_distance must be >= 1, got {min_distance}")
    peaks = (p >= threshold) & (p == ndimage.maximum_filter(p, size=2 * int(min_distance) + 1))
    if mask is not None:
        peaks &= np.asarray(mask, dtype=bool)
    grow = 2 * ((int(min_distance) - 1) // 2) + 1
    groups, _ = ndimage.label(ndimage.maximum_filter(peaks, size=grow), structure=_EIGHT)
    used = np.unique(groups[peaks])
    renumber = np.zeros(int(groups.max()) + 1, dtype=np.int32)
    renumber[used] = np.arange(1, used.size + 1, dtype=np.int32)
    return np.where(peaks, renumber[groups], 0).astype(np.int32)


def split_by_probability(
    binary: np.ndarray,
    probability: np.ndarray,
    min_distance: int = 3,
    threshold: float = 0.3,
    weight: float | None = None,
) -> np.ndarray:
    """Split the objects of a 2D binary image at learnt centres.

    The markers are the maxima of ``probability`` (:func:`probability_markers`, inside
    ``binary``); an object without one gets a marker at its deepest pixel, so nothing is
    removed. The relief flooded is ``-(d + weight p)``: the distance ``d`` to the
    background raised by the probability ``p``, so the boundaries fall where both are
    low.

    Parameters
    ----------
    binary
        2D boolean image of the objects (e.g. the fibre classes of a segmentation).
    probability
        2D probability of the object centres, in [0, 1].
    min_distance, threshold
        As in :func:`probability_markers`.
    weight
        Weight of the probability in the relief [pixels]; default ``min_distance``.

    Returns
    -------
    numpy.ndarray
        ``int32`` labels ``1 ... n``, 0 in the background.
    """
    binary = np.asarray(binary, dtype=bool)
    if binary.shape != np.shape(probability):
        raise ValueError(f"binary {binary.shape} and probability must be equal")
    distance = ndimage.distance_transform_edt(binary)
    markers = probability_markers(probability, min_distance, threshold, binary)
    objects, n_objects = ndimage.label(binary, structure=_EIGHT)
    markers = _complete(markers, distance, objects, n_objects)
    w = float(min_distance if weight is None else weight)
    return watershed(-(distance + w * np.asarray(probability, np.float64)), markers, binary)


def split_at_peaks(
    probability: np.ndarray,
    min_distance: int = 3,
    peak: float = 0.5,
    body: float = 0.4,
) -> np.ndarray:
    """Cross-sections of a 2D probability map, e.g. of the fibre classes: one object per
    maximum, without thresholding the classes first.

    Every maximum of at least ``peak`` (:func:`probability_markers`) seeds an object,
    which takes the pixels of probability ``body`` or more that flow down to it (a
    watershed of ``-probability``). Pixels of the body reached by no maximum stay
    background, so a faint fibre is kept as long as its peak stands out, and a faint
    speck with no peak is dropped.

    Parameters
    ----------
    probability
        2D probability in [0, 1].
    min_distance
        Smallest distance between two maxima (a square window) [pixels]; about a fibre
        radius.
    peak
        Smallest probability of a maximum.
    body
        Smallest probability of a pixel of an object; at most ``peak``.

    Returns
    -------
    numpy.ndarray
        ``int32`` labels ``1 ... n``, 0 in the background.
    """
    p = np.asarray(probability, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"probability must be 2D, got shape {p.shape}")
    if not 0.0 <= body <= peak:
        raise ValueError(f"need 0 <= body <= peak, got body {body}, peak {peak}")
    mask = p >= body
    markers = probability_markers(p, min_distance, peak, mask)
    return watershed(-p, markers, mask)


@numba.njit(cache=True)
def _flood(surface, markers, mask):
    """Priority flood from the markers over ``mask``, 8-connected; ties in arrival order."""
    h, w = surface.shape
    labels = markers.copy()
    n = h * w
    key = np.empty(n, np.float64)
    age = np.empty(n, np.int64)
    pix = np.empty(n, np.int64)
    queued = labels > 0
    size = 0
    count = 0

    for start in range(n):
        i, j = start // w, start % w
        if labels[i, j] <= 0:
            continue
        # push the marker pixel
        k = size
        size += 1
        key[k], age[k], pix[k] = surface[i, j], count, start
        count += 1
        while k > 0:
            p = (k - 1) // 2
            if key[p] < key[k] or (key[p] == key[k] and age[p] < age[k]):
                break
            key[p], key[k] = key[k], key[p]
            age[p], age[k] = age[k], age[p]
            pix[p], pix[k] = pix[k], pix[p]
            k = p

    while size > 0:
        top = pix[0]
        size -= 1
        key[0], age[0], pix[0] = key[size], age[size], pix[size]
        k = 0
        while True:
            a, b = 2 * k + 1, 2 * k + 2
            m = k
            if a < size and (key[a] < key[m] or (key[a] == key[m] and age[a] < age[m])):
                m = a
            if b < size and (key[b] < key[m] or (key[b] == key[m] and age[b] < age[m])):
                m = b
            if m == k:
                break
            key[m], key[k] = key[k], key[m]
            age[m], age[k] = age[k], age[m]
            pix[m], pix[k] = pix[k], pix[m]
            k = m
        i, j = top // w, top % w
        lab = labels[i, j]
        for di in range(-1, 2):
            y = i + di
            if y < 0 or y >= h:
                continue
            for dj in range(-1, 2):
                x = j + dj
                if x < 0 or x >= w or queued[y, x] or not mask[y, x]:
                    continue
                labels[y, x] = lab
                queued[y, x] = True
                k = size
                size += 1
                key[k], age[k], pix[k] = surface[y, x], count, y * w + x
                count += 1
                while k > 0:
                    p = (k - 1) // 2
                    if key[p] < key[k] or (key[p] == key[k] and age[p] < age[k]):
                        break
                    key[p], key[k] = key[k], key[p]
                    age[p], age[k] = age[k], age[p]
                    pix[p], pix[k] = pix[k], pix[p]
                    k = p
    return labels


def watershed(
    surface: np.ndarray, markers: np.ndarray, mask: np.ndarray | None = None
) -> np.ndarray:
    """Marker-controlled watershed of a 2D surface.

    The markers grow over ``mask`` in order of increasing ``surface`` (8-connected
    neighbours; pixels of equal height in the order they were reached), each pixel taking
    the label of the neighbour that reached it first. There are no watershed lines.

    Parameters
    ----------
    surface
        2D relief to flood, e.g. the negated distance map.
    markers
        2D integer seeds ``1 ... n``, 0 elsewhere.
    mask
        2D boolean: the pixels to label; default all. Pixels outside stay 0, and so do
        pixels of the mask that no marker can reach.

    Returns
    -------
    numpy.ndarray
        ``int32`` labels of ``surface``'s shape.
    """
    surface = np.ascontiguousarray(surface, dtype=np.float64)
    markers = np.ascontiguousarray(markers, dtype=np.int32)
    if surface.ndim != 2 or markers.shape != surface.shape:
        raise ValueError(f"surface {surface.shape} and markers {markers.shape} must be equal 2D")
    if mask is None:
        mask = np.ones(surface.shape, dtype=bool)
    mask = np.ascontiguousarray(mask, dtype=bool)
    if mask.shape != surface.shape:
        raise ValueError(f"mask {mask.shape} must match the surface {surface.shape}")
    return _flood(surface, np.where(mask, markers, 0).astype(np.int32), mask)


def split(binary: np.ndarray, min_distance: int = 3) -> np.ndarray:
    """Split the touching objects of a 2D binary image.

    The distance to the background is flooded from :func:`distance_markers`.

    Parameters
    ----------
    binary
        2D boolean image, True in the objects (e.g. from :func:`binarize`).
    min_distance
        Smallest distance between two object centres [pixels]; about the radius of one
        object. Larger merges more, smaller splits more.

    Returns
    -------
    numpy.ndarray
        ``int32`` labels ``1 ... n`` of the objects, 0 in the background.
    """
    binary = np.asarray(binary, dtype=bool)
    if binary.ndim != 2:
        raise ValueError(f"binary must be 2D, got shape {binary.shape}")
    distance = ndimage.distance_transform_edt(binary)
    return watershed(-distance, distance_markers(distance, min_distance), binary)


def split_stack(
    binary: np.ndarray,
    min_distance: int | None = 3,
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Objects of every slice of a binary stack, with labels unique over the stack.

    Parameters
    ----------
    binary
        ``(n, H, W)`` boolean, the slices along the first axis.
    min_distance
        As in :func:`split`; ``None`` does not split: the objects are the connected
        components (8-connected) of each slice.
    progress
        Called as ``progress(done, total)`` after each slice; an exception raised in it
        stops the run.

    Returns
    -------
    numpy.ndarray
        ``int32`` labels of ``binary``'s shape: the objects of slice ``k`` follow those of
        slice ``k - 1``; 0 in the background.
    """
    binary = np.asarray(binary, dtype=bool)
    if binary.ndim != 3:
        raise ValueError(f"binary must be (n, H, W), got shape {binary.shape}")
    out = np.zeros(binary.shape, dtype=np.int32)
    offset = 0
    n = binary.shape[0]
    for k in range(n):
        if min_distance is None:
            lab, _ = ndimage.label(binary[k], structure=_EIGHT)
            lab = lab.astype(np.int32)
        else:
            lab = split(binary[k], min_distance)
        found = int(lab.max())
        out[k] = np.where(lab > 0, lab + offset, 0)
        offset += found
        if progress is not None:
            progress(k + 1, n)
    return out
