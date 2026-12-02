"""Structure tensor of a 3D volume.

Coordinates
-----------
Volumes are indexed ``volume[z, y, x]`` like an image stack: ``x`` the column (rightwards),
``y`` the row (downwards), ``z`` the slice (the nominal fibre direction). See the
*Coordinate system* page of the documentation.

The structure tensor is stored as its six upper-triangular components in array-axis
order, shape ``(6, z, y, x)``::

    [S_zz, S_zy, S_zx, S_yy, S_yx, S_xx]

Method
------
Gradients by the Sobel operator, their outer products averaged by a Gaussian window of
standard deviation ``sigma`` (the integration scale), the same operations as
:func:`skimage.feature.structure_tensor`. The volume can be processed in slabs along
``z``; each slab is padded with the neighbouring slices the filters reach
(Sobel 1 + Gaussian ``int(4 sigma + 0.5)``), so the result does not depend on the slab
size.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations_with_replacement

import numpy as np
from scipy import ndimage

__all__ = ["COMPONENTS", "structure_tensor"]

logger = logging.getLogger(__name__)

#: Component order of the first axis of a structure tensor array.
COMPONENTS = ("zz", "zy", "zx", "yy", "yx", "xx")

_TRUNCATE = 4.0  # Gaussian truncation, in units of sigma (scipy/skimage default)


def _halo(sigma: float) -> int:
    return 1 + int(_TRUNCATE * sigma + 0.5)


def _tensor_of(block: np.ndarray, sigma: float, mode: str) -> np.ndarray:
    grads = [ndimage.sobel(block, axis=i, mode=mode) for i in range(3)]
    out = np.empty((6, *block.shape), dtype=np.float32)
    for k, (i, j) in enumerate(combinations_with_replacement(range(3), 2)):
        ndimage.gaussian_filter(
            grads[i] * grads[j], sigma=sigma, mode=mode, truncate=_TRUNCATE, output=out[k]
        )
    return out


def structure_tensor(
    volume: np.ndarray,
    sigma: float,
    mode: str = "nearest",
    chunk_size: int | None = None,
    workers: int = 1,
    progress=None,
) -> np.ndarray:
    """Structure tensor of a 3D volume.

    Parameters
    ----------
    volume
        Grayscale volume ``(z, y, x)``.
    sigma
        Integration scale in voxels: the standard deviation of the Gaussian window that
        averages the gradient outer products. Comparable to the fibre diameter follows
        single fibres; larger averages over bundles.
    mode
        Boundary handling at the volume faces, as in :func:`scipy.ndimage.gaussian_filter`
        (``"nearest"``, ``"reflect"``, ``"mirror"``, ``"constant"``, ``"wrap"``).
        ``"wrap"`` requires ``chunk_size=None``.
    chunk_size
        Slices per slab along ``z``; ``None`` processes the whole volume at once.
        Slabs bound the working memory; the result is the same either way.
    workers
        Slabs processed concurrently (threads).
    progress
        Called as ``progress(done, total)`` after each slab (once for a single block). An
        exception raised in it stops the computation and propagates.

    Returns
    -------
    numpy.ndarray
        ``float32`` array of shape ``(6, z, y, x)``, components in the order of
        :data:`COMPONENTS`.
    """
    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError(f"volume must be 3D (z, y, x), got shape {volume.shape}")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if mode == "wrap" and chunk_size is not None:
        raise ValueError("mode='wrap' needs the whole volume: use chunk_size=None")
    vol = volume.astype(np.float32, copy=False)
    n = vol.shape[0]
    if chunk_size is None or chunk_size >= n:
        out = _tensor_of(vol, sigma, mode)
        if progress is not None:
            progress(1, 1)
        return out

    halo = _halo(sigma)
    out = np.empty((6, *vol.shape), dtype=np.float32)
    starts = range(0, n, chunk_size)

    def run(z0: int) -> None:
        z1 = min(z0 + chunk_size, n)
        lo, hi = max(z0 - halo, 0), min(z1 + halo, n)
        out[:, z0:z1] = _tensor_of(vol[lo:hi], sigma, mode)[:, z0 - lo : z1 - lo]

    logger.info("structure tensor: %s, sigma %g, %d slab(s)", vol.shape, sigma, len(starts))
    total = len(starts)
    if workers <= 1:
        for done, z0 in enumerate(starts, start=1):
            run(z0)
            if progress is not None:
                progress(done, total)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done, _ in enumerate(pool.map(run, starts), start=1):
                if progress is not None:
                    progress(done, total)
    return out
