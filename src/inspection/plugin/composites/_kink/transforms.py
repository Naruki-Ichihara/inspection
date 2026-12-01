"""Off-axis ply stiffnesses and the angle-continuous stability potential.

The classical laminate transforms, plus the two quantities that carry microbuckling
softening continuously from an aligned ply (theta = 0) to a 90 degree one: the shear
barrier :func:`stability_stiffness` and the fibre-bending barrier :func:`fib_term`, both
weighted by the fibre-direction stress fraction ``cos^4(theta)``.
"""

import numpy as np

from ..shear import tau_from_gamma
from .ply import KinkPly


def ex_axial(mat: KinkPly, theta_deg):
    """Axial (loading-direction) modulus of a ply rotated by theta."""
    t = np.deg2rad(theta_deg)
    c, s = np.cos(t), np.sin(t)
    return 1.0 / (
        c**4 / mat.E1 + s**4 / mat.E2 + (1.0 / mat.G12 - 2.0 * mat.nu12 / mat.E1) * s**2 * c**2
    )


def q66(mat: KinkPly, theta_deg):
    """Transformed in-plane shear stiffness Q66_bar(theta) (elastic)."""
    t = np.deg2rad(theta_deg)
    c, s = np.cos(t), np.sin(t)
    nu21 = mat.nu12 * mat.E2 / mat.E1
    den = 1.0 - mat.nu12 * nu21
    q11, q22, q12, q6 = mat.E1 / den, mat.E2 / den, mat.nu12 * mat.E2 / den, mat.G12
    return (q11 + q22 - 2 * q12 - 2 * q6) * s**2 * c**2 + q6 * (s**4 + c**4)


def _cos4(theta_deg):
    c = np.cos(np.deg2rad(theta_deg))
    return c**4


def stability_stiffness(mat: KinkPly, theta_deg, g_kink):
    """Shear barrier of the kink mode: ``Q66(theta) + (G^t - G12) cos^4(theta)``.

    theta = 0 gives the microbuckling tangent ``G^t``; theta = 90 the linear ``Q66(90)``.
    """
    return q66(mat, theta_deg) + (g_kink - mat.G12) * _cos4(theta_deg)


def fib_term(mat: KinkPly, theta_deg, w):
    """Fibre-bending (Euler) barrier ``(A_FIB / w^2) cos^4(theta)``."""
    return (mat.A_FIB / w**2) * _cos4(theta_deg)


def shear_resist(mat: KinkPly, theta_deg, gamma):
    """``R(theta, g) = Q66(theta) g + cos^4(theta) [tau(g) - G12 g]``.

    The integral of :func:`stability_stiffness` (``dR/dg`` equals it exactly); odd in g.
    """
    tau = tau_from_gamma(mat.law, gamma)
    return q66(mat, theta_deg) * gamma + _cos4(theta_deg) * (tau - mat.G12 * gamma)
