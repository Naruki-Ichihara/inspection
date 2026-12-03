"""Gaussian derivative features of a 2D image.

For every scale ``sigma``, the image is convolved with the derivatives of a Gaussian of
all orders ``(o_y, o_x)`` with ``o_y + o_x <= 4``: the smoothed image, 2 first, 3 second,
4 third and 5 fourth derivatives, 15 features per scale. Borders are handled by
replicating the edge pixels.

Examples
--------
>>> import numpy as np
>>> from inspection.plugin.insegt.features import gaussian_features
>>> f = gaussian_features(np.zeros((8, 9)), sigmas=(1.0, 2.0))
>>> f.shape, f.dtype
((8, 9, 30), dtype('float32'))
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter

__all__ = ["MAX_ORDER", "derivative_orders", "gaussian_features", "n_features"]

MAX_ORDER = 4
"""Highest total order of the derivatives."""


def derivative_orders(max_order: int = MAX_ORDER) -> list[tuple[int, int]]:
    """The derivative orders ``(o_y, o_x)``, by total order, then by ``o_x``."""
    return [(total - ox, ox) for total in range(max_order + 1) for ox in range(total + 1)]


def n_features(sigmas: Sequence[float]) -> int:
    """Length of the feature vector for these scales."""
    return len(sigmas) * len(derivative_orders())


def gaussian_features(image: np.ndarray, sigmas: Sequence[float], workers: int = 1) -> np.ndarray:
    """Gaussian derivative features of every pixel.

    Parameters
    ----------
    image : ndarray, shape (H, W)
        Grey values, any real dtype.
    sigmas : sequence of float
        Standard deviations of the Gaussians [pixels], each > 0.
    workers : int
        Features computed concurrently (threads); the result is the same either way.

    Returns
    -------
    ndarray, shape (H, W, F), float32
        ``F = 15 len(sigmas)``; scale-major, the orders as in :func:`derivative_orders`.
    """
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError(f"image must be 2D, got shape {image.shape}")
    if len(sigmas) == 0 or min(sigmas) <= 0:
        raise ValueError("sigmas must be a non-empty sequence of positive values")
    src = image.astype(np.float32, copy=False)
    orders = derivative_orders()
    jobs = [(float(s), order) for s in sigmas for order in orders]
    out = np.empty(image.shape + (len(jobs),), dtype=np.float32)

    def run(f: int) -> None:
        s, order = jobs[f]
        out[..., f] = gaussian_filter(src, s, order=order, mode="nearest")

    if workers <= 1:
        for f in range(len(jobs)):
            run(f)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run, range(len(jobs))))
    return out
