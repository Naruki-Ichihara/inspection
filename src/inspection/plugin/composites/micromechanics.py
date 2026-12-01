"""Matrix-to-ply homogenisation by Halpin-Tsai.

A neat-resin shear law cannot be used for a ply as it is: the ply's ``G12`` is several
times the resin's ``G_m``. :func:`matrix_to_ply` carries the whole Ramberg-Osgood law up,
not just the modulus, by **iso-stress** scaling, consistent with Halpin-Tsai's own
series assumption, and preserving the 0.7-secant convention::

    G12 = s G_m,   tau_y unchanged,   K -> K / s,   n unchanged,   s = G12 / G_m

Every constituent property is passed explicitly (:class:`HalpinTsaiParams` has no
defaults), so no generic value enters a result unnoticed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .material import ShearLaw

__all__ = ["HalpinTsaiParams", "HomogenisedPly", "halpin_tsai", "matrix_to_ply"]


def halpin_tsai(matrix_modulus: float, fiber_modulus: float, Vf: float, xi: float) -> float:
    """Halpin-Tsai estimate of a composite modulus.

    .. math::

        M = M_m \\frac{1 + \\xi \\eta V_f}{1 - \\eta V_f}, \\qquad
        \\eta = \\frac{M_f/M_m - 1}{M_f/M_m + \\xi}

    Parameters
    ----------
    matrix_modulus
        Matrix modulus :math:`M_m`.
    fiber_modulus
        Fibre modulus :math:`M_f`, same unit. ``math.inf`` gives the rigid-fibre limit
        :math:`M_m (1 + \\xi V_f)/(1 - V_f)`, an upper bound.
    Vf
        Fibre volume fraction, in (0, 1).
    xi
        Reinforcing factor: 1 for ``G12``, 2 for ``E2`` (circular fibres).

    Returns
    -------
    float
        The homogenised modulus, same unit as the inputs.

    Raises
    ------
    ValueError
        If ``Vf`` is outside (0, 1), a modulus is not positive, ``xi`` is negative, or
        the denominator :math:`1 - \\eta V_f` is not positive.
    """
    if not 0.0 < Vf < 1.0:
        raise ValueError(f"Vf must be in (0, 1), got {Vf}")
    if matrix_modulus <= 0:
        raise ValueError(f"matrix_modulus must be positive, got {matrix_modulus}")
    if fiber_modulus <= 0:
        raise ValueError(f"fiber_modulus must be positive, got {fiber_modulus}")
    if xi < 0:
        raise ValueError(f"xi must be non-negative, got {xi}")
    if math.isinf(fiber_modulus):
        return matrix_modulus * (1.0 + xi * Vf) / (1.0 - Vf)
    ratio = fiber_modulus / matrix_modulus
    eta = (ratio - 1.0) / (ratio + xi)
    denominator = 1.0 - eta * Vf
    if denominator <= 0:
        raise ValueError(f"Halpin-Tsai breaks down: 1 - eta Vf = {denominator:.4g}")
    return matrix_modulus * (1.0 + xi * eta * Vf) / denominator


@dataclass(frozen=True, slots=True)
class HalpinTsaiParams:
    """Constituent properties for :func:`matrix_to_ply`. No defaults: pass every value."""

    Vf: float
    """Fibre volume fraction."""
    fiber_shear_modulus: float
    """Fibre axial shear modulus ``G_f12`` (MPa); ``math.inf`` for a rigid fibre."""
    fiber_transverse_modulus: float
    """Fibre transverse modulus ``E_f2`` (MPa); ``math.inf`` for a rigid fibre."""
    matrix_poisson_ratio: float
    """Matrix Poisson ratio ``nu_m``; turns ``G_m`` into ``E_m``."""
    fiber_poisson_ratio: float
    """Fibre Poisson ratio ``nu_f12``; enters the ply ``nu12``."""
    xi_shear: float
    """Reinforcing factor for ``G12`` (1 for circular fibres)."""
    xi_transverse: float
    """Reinforcing factor for ``E2`` (2 for circular fibres)."""


@dataclass(frozen=True, slots=True)
class HomogenisedPly:
    """Ply properties from :func:`matrix_to_ply`."""

    shear_law: ShearLaw
    """Ply shear law (iso-stress scaled)."""
    E2: float
    """Transverse modulus (MPa)."""
    nu12: float
    """Major Poisson ratio, rule of mixtures."""
    E_m: float
    """Matrix Young modulus ``2 G_m (1 + nu_m)`` (MPa)."""
    shear_scale: float
    """``s = G12 / G_m``."""


def matrix_to_ply(matrix_law: ShearLaw, params: HalpinTsaiParams) -> HomogenisedPly:
    """Homogenise a matrix Ramberg-Osgood shear law to ply level.

    Parameters
    ----------
    matrix_law
        Neat-resin shear law; its ``G12`` is the matrix shear modulus ``G_m``.
    params
        Constituent properties.

    Returns
    -------
    HomogenisedPly
        Ply shear law, ``E2``, ``nu12`` and the matrix ``E_m``.
    """
    g_m = matrix_law.G12
    if g_m <= 0:
        raise ValueError(f"matrix shear modulus must be positive, got {g_m}")
    e_m = 2.0 * g_m * (1.0 + params.matrix_poisson_ratio)
    g12 = halpin_tsai(g_m, params.fiber_shear_modulus, params.Vf, params.xi_shear)
    e2 = halpin_tsai(e_m, params.fiber_transverse_modulus, params.Vf, params.xi_transverse)
    nu12 = params.Vf * params.fiber_poisson_ratio + (1.0 - params.Vf) * params.matrix_poisson_ratio
    s = g12 / g_m
    law = ShearLaw(G12=g12, tau_y=matrix_law.tau_y, K=matrix_law.K / s, n=matrix_law.n)
    return HomogenisedPly(shear_law=law, E2=e2, nu12=nu12, E_m=e_m, shear_scale=s)
