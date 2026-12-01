"""Ramberg-Osgood shear law.

.. math::

    \\gamma(\\tau) = \\frac{\\tau}{G_{12}} + K \\left(\\frac{|\\tau|}{\\tau_y}\\right)^n
    \\operatorname{sign}\\tau

The law is odd in :math:`\\tau` (shearing the other way costs the same), so its tangent
modulus is even. ``tau_y`` and ``K`` enter only through ``K / tau_y**n``; they are
meaningful as a pair, by convention the 0.7-secant one (see :mod:`.shear_fit`).

All functions take a :class:`~inspection.plugin.composites.material.ShearLaw`. For a matrix law,
``G12`` is the matrix shear modulus.
"""

from __future__ import annotations

import numba
import numpy as np

from .material import ShearLaw

__all__ = ["gamma_from_tau", "tangent_modulus", "tau_from_gamma"]


def gamma_from_tau(law: ShearLaw, tau):
    """Shear strain at a given shear stress.

    Parameters
    ----------
    law
        The shear law.
    tau
        Shear stress (MPa), scalar or array.

    Returns
    -------
    numpy.ndarray
        Shear strain, same shape as ``tau``.
    """
    t = np.asarray(tau, dtype=float)
    return t / law.G12 + law.K * (np.abs(t) / law.tau_y) ** law.n * np.sign(t)


def tangent_modulus(law: ShearLaw, tau):
    """Tangent shear modulus :math:`d\\tau/d\\gamma` at a given shear stress.

    Even in ``tau``: ``|tau|`` keeps a non-integer ``n`` off negative bases.

    Parameters
    ----------
    law
        The shear law.
    tau
        Shear stress (MPa), scalar or array.

    Returns
    -------
    numpy.ndarray
        Tangent modulus (MPa), same shape as ``tau``.
    """
    t = np.abs(np.asarray(tau, dtype=float))
    return 1.0 / (1.0 / law.G12 + law.n * law.K / law.tau_y * (t / law.tau_y) ** (law.n - 1.0))


def tau_from_gamma(law: ShearLaw, gamma, iters: int = 60):
    """Shear stress at a given shear strain: the exact inverse of :func:`gamma_from_tau`.

    Newton's method per point, started from the tighter of the two upper bounds
    ``G12 |gamma|`` (elastic) and ``tau_y (|gamma|/K)**(1/n)`` (plastic). The law is
    convex in ``tau`` for ``n > 1``, so Newton from an upper bound descends monotonically
    to the root. Points are independent and solved in parallel.

    Parameters
    ----------
    law
        The shear law.
    gamma
        Shear strain, scalar or array.
    iters
        Maximum Newton iterations per point.

    Returns
    -------
    numpy.ndarray
        Shear stress (MPa), same shape as ``gamma``.
    """
    g = np.asarray(gamma, dtype=float)
    out = np.empty(g.size, dtype=float)
    _tau_from_gamma_kernel(
        np.ascontiguousarray(g.ravel()), law.G12, law.K, law.tau_y, law.n, int(iters), out
    )
    return out.reshape(g.shape)


@numba.njit(parallel=True, cache=True)
def _tau_from_gamma_kernel(g, G12, K, tau_y, n, iters, out):  # pragma: no cover
    inv_n = 1.0 / n
    for i in numba.prange(g.shape[0]):
        gi = g[i]
        if gi == 0.0:
            out[i] = 0.0
            continue
        sgn = 1.0
        if gi < 0.0:
            sgn = -1.0
            gi = -gi
        t = G12 * gi  # elastic upper bound
        tp = tau_y * (gi / K) ** inv_n  # plastic upper bound
        if tp < t:
            t = tp
        for _ in range(iters):
            r = t / G12 + K * (t / tau_y) ** n - gi
            d = 1.0 / G12 + n * K / tau_y * (t / tau_y) ** (n - 1.0)
            step = r / d
            t = t - step
            if t < 0.0:
                t = 0.0
            if abs(step) < 1e-15 * (t if t > 1.0 else 1.0):
                break
        out[i] = sgn * t
