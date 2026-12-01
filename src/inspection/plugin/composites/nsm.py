"""Near-surface model (NSM): kink initiation of a UD ply at a given strain gradient.

Kinking is decided in a surface layer a few ``ell`` deep, so the model works on a
half-space ``Z >= 0`` from the compressed face, with the Gaussian ansatz

.. math::

    \\gamma(Z) = \\gamma_b + D\\,A(Z), \\qquad A(Z) = e^{-Z^2/(4\\ell^2)}

for both the rotation and the kink mode, under the linear total strain
``eps(Z) = eps_s - kappa Z``. The unknowns ``(eps_s, gamma_b, D, ell)`` satisfy two Galerkin
equations of the field equilibrium (weights ``A`` and ``A^2``), the Rayleigh quotient
``lambda = 0`` and its stationarity in ``ell``; ``eps_s`` is then minimised over the mode
length. The beam thickness enters only through ``kappa``.

The solution needs a starting state near it: a
:class:`~inspection.plugin.composites.gkm.BendingResult` of the same material and
``phi0`` (``seed``). From the seed's curvature the solution is continued to ``kappa`` in
steps of at most 1.5x; the result does not depend on the seed.

Conventions as :mod:`~inspection.plugin.composites.gkm`: tension positive, strains as fractions,
MPa, mm, 1/mm, ``phi0`` in degrees.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import fsolve, minimize_scalar

from ._kink.field import _A_axial
from ._kink.ply import KinkPly
from .gkm import BendingResult
from .material import Material
from .shear import tangent_modulus, tau_from_gamma

__all__ = ["NearSurfaceProfile", "NearSurfaceResult", "NotConverged", "profile", "solve"]

_U = np.linspace(0.0, 14.0, 2801)  # Z / ell: A = exp(-49) at the end
_A = np.exp(-(_U**2) / 4.0)
_A2 = _A * (_U**2 / 4.0 - 0.5)  # ell^2 A''
_SIG_SCALE = 1.0e3  # MPa: residuals in these units for the tolerance


class NotConverged(RuntimeError):
    """The near-surface equations could not be solved from the given seed."""


@dataclass(frozen=True, slots=True)
class NearSurfaceResult:
    """Kink initiation at a strain gradient (tension positive)."""

    material: Material = field(repr=False)
    phi0: float
    """Initial misalignment (deg)."""
    kappa: float
    """Strain gradient (1/mm)."""
    stress_s: float
    """Axial stress at the surface (MPa, negative)."""
    strain_s: float
    """Total axial strain at the surface (negative)."""
    fiber_strain_s: float
    """Fibre-direction strain at the surface (negative)."""
    gamma_s: float
    """Fibre rotation at the surface (rad), ``gamma_b + D``."""
    gamma_b: float
    """Rotation far below the surface (rad)."""
    D: float
    """Rotation drop from the bulk to the surface (rad)."""
    ell: float
    """Depth scale of the Gaussian (mm); 3 ell holds 99.7 % of the mode's A^2 weight."""
    mode_length: float
    """Critical mode length ``w*`` (mm)."""


@dataclass(frozen=True, slots=True)
class NearSurfaceProfile:
    """Fields of a :class:`NearSurfaceResult` at given depths."""

    depth: np.ndarray
    """Depth from the compressed surface (mm)."""
    gamma: np.ndarray
    """Fibre rotation (rad)."""
    stress: np.ndarray
    """Axial stress (MPa)."""
    potential: np.ndarray
    """Potential ``V = G_t + X + sigma_x`` of the stability operator (MPa)."""
    mode: np.ndarray
    """Kink mode ``A(depth)``, 1 at the surface."""


class _Model:
    def __init__(self, m: Material, phi0_deg: float):
        self.ply = KinkPly.from_material(m)
        self.phi0 = np.deg2rad(phi0_deg)
        self.agyz = self.ply.X_FIB * self.ply.S_mode

    def tau(self, g):
        return tau_from_gamma(self.ply.law, np.maximum(g, 0.0))

    def g_tan(self, g):
        return tangent_modulus(self.ply.law, self.tau(g))

    def stress(self, eps, gam):
        """Compressive sigma_x and fibre strain from the compressive total strain."""
        psi = self.phi0 + gam
        ef = eps - (self.phi0 * gam + 0.5 * gam**2)
        return ef / _A_axial(self.ply, psi, ef), ef

    def fields(self, x, kap):
        eps_s, gb, D, lnl = x
        ell = np.exp(lnl)
        z = _U * ell
        gam = gb + D * _A
        sig, ef = self.stress(eps_s - kap * z, gam)
        return z, ell, gam, D * _A2 / ell**2, sig, ef

    @staticmethod
    def _rayleigh(lp, z, b, V):
        Ap = np.exp(-(z**2) / (4.0 * lp**2))
        dA = -z / (2.0 * lp**2) * Ap
        return (b * np.trapezoid(dA**2, z) + np.trapezoid(V * Ap**2, z)) / np.trapezoid(Ap**2, z)

    def residuals(self, x, kap, b):
        z, ell, gam, g2, sig, _ = self.fields(x, kap)
        xf = self.agyz / b
        r = -b * g2 + self.tau(gam) + xf * gam - sig * (self.phi0 + gam)
        eqs = [np.trapezoid(r * _A**p, z) / np.trapezoid(_A**p, z) for p in (1, 2)]
        V = self.g_tan(gam) + xf - sig
        d = 1e-4
        lam = self._rayleigh(ell, z, b, V)
        dlam = (self._rayleigh(ell * (1 + d), z, b, V) - self._rayleigh(ell * (1 - d), z, b, V)) / (
            2 * d
        )
        return np.array([*eqs, lam, dlam])

    def solve_b(self, kap, b, x0):
        def f(x):
            return self.residuals(x, kap, b) / _SIG_SCALE

        x, _, ier, _ = fsolve(f, x0, full_output=True, xtol=1e-12)
        if ier != 1 or np.max(np.abs(f(x))) > 1e-8 or x[2] <= 0.0:
            return None
        return x

    def guess(self, seed: BendingResult):
        z, gam = seed.depth, seed.gamma
        a = seed.mode / seed.mode[0]
        z_half = float(np.interp(0.5, a[::-1], z[::-1]))
        ell = z_half / (2.0 * np.sqrt(np.log(2.0)))
        gs = float(gam[0])
        sel = (z > 0.5 * ell) & (z < 3.0 * ell)
        B = 1.0 - np.exp(-(z[sel] ** 2) / (4.0 * ell**2))
        D = max(float(np.sum((gs - gam[sel]) * B) / np.sum(B * B)), 1e-6)
        b = self.ply.S_mode * seed.mode_length**2 / np.pi**2
        return np.array([-seed.strain_s, gs - D, D, np.log(ell)]), b

    def solve_at(self, kap, x0, b0):
        """Minimum of eps_s over b at kap, by continuation from (x0, b0). (b, x) or None."""
        best = None
        for direc in (1.0, -1.0):
            x, last = x0.copy(), None
            for t in np.linspace(0.0, 1.0, 31)[(1 if direc < 0 else 0) :]:
                b = b0 * 4.0 ** (direc * t)
                y = self.solve_b(kap, b, x)
                if y is None:
                    break
                x = y
                if best is None or y[0] < best[1][0]:
                    best = (b, y)
                if last is not None and y[0] > last + 1e-9 and best[0] != b:
                    break
                last = y[0]
        if best is None:
            return None
        bb, xb = best
        cache = {"x": xb}

        def eps_of(lnb):
            y = self.solve_b(kap, np.exp(lnb), cache["x"])
            if y is None:
                return 1.0
            cache["x"] = y
            return y[0]

        res = minimize_scalar(
            eps_of, bracket=(np.log(bb) - 0.05, np.log(bb), np.log(bb) + 0.05), tol=1e-6
        )
        b = float(np.exp(res.x))
        x = self.solve_b(kap, b, cache["x"])
        if x is None:
            b, x = bb, xb
        return b, x


def solve(m: Material, kappa: float, phi0: float, seed: BendingResult) -> NearSurfaceResult:
    """Kink initiation at strain gradient ``kappa``.

    Parameters
    ----------
    m
        Material (UD).
    kappa
        Strain gradient at the surface (1/mm).
    phi0
        Initial fibre misalignment (deg).
    seed
        A GKM bending result of the same material and ``phi0`` (UD), the starting state.

    Returns
    -------
    NearSurfaceResult

    Raises
    ------
    NotConverged
        If the equations cannot be solved along the continuation from the seed.
    """
    if seed.layup is not None:
        raise ValueError("the seed must be a UD bending result")
    model = _Model(m, phi0)
    x0, b0 = model.guess(seed)
    k0 = seed.kappa
    n_steps = int(np.ceil(abs(np.log(kappa / k0)) / np.log(1.5)))
    for k in np.geomspace(k0, kappa, n_steps + 1)[:-1] if n_steps > 0 else []:
        out = model.solve_at(float(k), x0, b0)
        if out is None:
            raise NotConverged(f"continuation from the seed failed at kappa = {k:.6g} 1/mm")
        b0, x0 = out
    out = model.solve_at(float(kappa), x0, b0)
    if out is None:
        raise NotConverged(f"no solution at kappa = {kappa:.6g} 1/mm")
    b, x = out
    _, ell, gam, _, sig, ef = model.fields(x, kappa)
    return NearSurfaceResult(
        material=m,
        phi0=float(phi0),
        kappa=float(kappa),
        stress_s=-float(sig[0]),
        strain_s=-float(x[0]),
        fiber_strain_s=-float(ef[0]),
        gamma_s=float(gam[0]),
        gamma_b=float(x[1]),
        D=float(x[2]),
        ell=float(ell),
        mode_length=float(np.pi * np.sqrt(b / model.ply.S_mode)),
    )


def profile(result: NearSurfaceResult, depth) -> NearSurfaceProfile:
    """Rotation, stress, potential and mode of a solved state at ``depth`` (mm) below the
    compressed surface."""
    model = _Model(result.material, result.phi0)
    z = np.asarray(depth, float)
    A = np.exp(-(z**2) / (4.0 * result.ell**2))
    gam = result.gamma_b + result.D * A
    sig, _ = model.stress(-result.strain_s - result.kappa * z, gam)
    b = model.ply.S_mode * result.mode_length**2 / np.pi**2
    V = model.g_tan(gam) + model.agyz / b - sig
    return NearSurfaceProfile(depth=z, gamma=gam, stress=-sig, potential=V, mode=A)
