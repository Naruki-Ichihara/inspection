"""Gradual kinking model (GKM): kink initiation in uniform compression and in bending.

The rotation field ``gamma(depth)`` of the fibres through the thickness is solved at every
load; the specimen kinks when the lowest eigenvalue of

.. math::

    -b A'' + \\left(G_t(\\gamma) + X + \\sigma_x\\right) A = \\lambda A,
    \\qquad A'(0) = A'(h) = 0

reaches zero (``b = G23 w^2/pi^2``, ``X = pi^2 Vf E_f (d_f/4)^2 / w^2``, ``sigma_x`` tension
positive). In bending every trial mode length ``w`` is marched together in curvature and
the first to go unstable fixes ``w*``; the state returned is refined to ``lambda = 0``. In
uniform compression the mode is flat (``w -> infinity``).

Conventions: tension positive (stresses and strains at kinking are negative), strains as
fractions, stress in MPa, lengths in mm, curvature in 1/mm, ``phi0`` in degrees.
``depth`` runs through the beam thickness from the compressed face (``depth = 0``); it is
not the ``z`` axis of a CT volume.

Examples
--------
>>> from inspection.plugin.composites import gkm, material                      # doctest: +SKIP
>>> m = material.load("IM7/8552")                                     # doctest: +SKIP
>>> gkm.compress(m, phi0=1.5).stress                                   # doctest: +SKIP
-1591.46...
>>> b = gkm.bend(m, phi0=1.5, thickness=4.0)                           # doctest: +SKIP
>>> b = gkm.bend(m, phi0=1.5, layup=[(0, 0.393), (90, 0.131), (0, 3.476)])  # doctest: +SKIP
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ._kink.bending import flat_march, multi_w_bending_march, ply_kernel, ud_kernel
from ._kink.field import fibre_strain
from ._kink.ply import KinkPly
from ._kink.stability import sl_lowest
from ._kink.transforms import _cos4
from .material import Material

__all__ = ["BendingResult", "CompressionResult", "KinkNotReached", "Settings", "bend", "compress"]

_BC = ("neumann", "neumann")  # both faces free
_COMPRESSION_DEPTH = 2.0  # mm: uniform compression does not depend on it


class KinkNotReached(RuntimeError):
    """No kink before the strain limit ``Settings.max_strain``."""


@dataclass(frozen=True, slots=True)
class Settings:
    """Numerical settings. The defaults are those of the thickness-effect paper."""

    n_nodes: int = 2001
    """Nodes through the thickness."""
    w_min: float = 0.02
    """Shortest trial mode length (mm)."""
    w_max: float = 4.0
    """Longest trial mode length (mm)."""
    n_w: int = 32
    """Trial mode lengths, log-spaced."""
    n_kappa: int = 200
    """Curvature steps up to a surface strain of ``max_strain`` (bending)."""
    max_strain: float = 0.05
    """The march stops here if nothing kinks."""
    n_strain: int = 400
    """Strain steps up to ``max_strain`` (uniform compression)."""

    def w_grid(self) -> np.ndarray:
        """The trial mode lengths (mm)."""
        return np.exp(np.linspace(np.log(self.w_min), np.log(self.w_max), self.n_w))


@dataclass(frozen=True, slots=True)
class CompressionResult:
    """Kink initiation in uniform compression (tension positive)."""

    phi0: float
    """Initial misalignment (deg)."""
    stress: float
    """Axial stress at kinking (MPa, negative)."""
    strain: float
    """Total axial strain at kinking (negative)."""
    fiber_strain: float
    """Fibre-direction strain at kinking (negative)."""
    gamma: float
    """Fibre rotation at kinking (rad), uniform."""


@dataclass(frozen=True, slots=True)
class BendingResult:
    """Kink initiation in pure bending (tension positive)."""

    phi0: float
    """Initial misalignment (deg)."""
    thickness: float
    """Beam thickness (mm)."""
    layup: tuple[tuple[float, float], ...] | None
    """``(angle, thickness)`` from the compressed face, or ``None`` for UD."""
    kappa: float
    """Curvature at kinking (1/mm)."""
    stress_s: float
    """Axial stress at the compressed face (MPa, negative)."""
    strain_s: float
    """Total axial strain at the compressed face (negative)."""
    fiber_strain_s: float
    """Fibre-direction strain at the compressed face (negative); NaN if that ply is not 0 deg."""
    neutral_axis: float
    """Depth of the neutral axis from the compressed face (mm)."""
    mode_length: float
    """Critical mode length ``w*`` (mm)."""
    depth: np.ndarray = field(repr=False)
    """Node depths through the thickness from the compressed face (mm)."""
    angle: np.ndarray = field(repr=False)
    """Ply angle at each node (deg)."""
    stress: np.ndarray = field(repr=False)
    """Axial stress through the thickness (MPa)."""
    gamma: np.ndarray = field(repr=False)
    """Fibre rotation through the thickness (rad)."""
    mode: np.ndarray = field(repr=False)
    """Kink mode ``A(depth)``, maximum 1."""
    curvature: np.ndarray = field(repr=False)
    """Curvature history from 0 up to ``kappa`` (1/mm), of the critical mode length."""
    moment: np.ndarray = field(repr=False)
    """Bending moment per unit width at each ``curvature`` (N mm/mm), that of the axial
    stress about the neutral axis; positive."""


def compress(m: Material, phi0: float, settings: Settings = Settings()) -> CompressionResult:
    """Kink initiation of a UD ply in uniform compression.

    Parameters
    ----------
    m
        Material.
    phi0
        Initial fibre misalignment (deg), uniform.
    settings
        Numerical settings (``n_nodes``, ``max_strain``, ``n_strain`` are used).

    Returns
    -------
    CompressionResult

    Raises
    ------
    KinkNotReached
        If nothing kinks below ``settings.max_strain``.
    """
    ply = KinkPly.from_material(m)
    n = settings.n_nodes
    z = np.linspace(0.0, _COMPRESSION_DEPTH, n)
    dx = float(z[1] - z[0])
    phi = np.full(n, np.deg2rad(phi0))
    r = flat_march(
        ply, z, dx, np.zeros(n), phi, np.linspace(1e-4, settings.max_strain, settings.n_strain), _BC
    )
    if r is None:
        raise KinkNotReached(f"no kink below a strain of {settings.max_strain}")
    sig = float(np.trapezoid(-r["sig"], z) / _COMPRESSION_DEPTH)
    g = float(np.mean(r["gamma"]))
    eps_f = float(fibre_strain(ply, sig, np.deg2rad(phi0) + g))
    return CompressionResult(
        phi0=float(phi0), stress=-sig, strain=-float(r["eps_c"]), fiber_strain=-eps_f, gamma=g
    )


def _angles(z: np.ndarray, layup: Sequence[tuple[float, float]]) -> np.ndarray:
    """Ply angle at each node; a node on an interface belongs to the deeper ply."""
    bounds = np.cumsum([t for _, t in layup])
    idx = np.minimum(np.searchsorted(bounds, z, side="right"), len(layup) - 1)
    return np.asarray([a for a, _ in layup], float)[idx]


def bend(
    m: Material,
    phi0: float,
    thickness: float | None = None,
    layup: Sequence[tuple[float, float]] | None = None,
    settings: Settings = Settings(),
    progress=None,
) -> BendingResult:
    """Kink initiation in pure bending, marched in curvature.

    Parameters
    ----------
    m
        Material of every ply.
    phi0
        Initial fibre misalignment (deg), uniform through the thickness.
    thickness
        Beam thickness (mm) of a UD beam. Give this or ``layup``.
    layup
        Plies from the compressed face to the tensile face, ``[(angle_deg, thickness_mm),
        ...]``; the beam thickness is their sum.
    settings
        Numerical settings.
    progress
        Called as ``progress(done, total)`` after each curvature step (``total`` steps
        reach ``settings.max_strain``; kinking usually stops the march well before). An
        exception raised in it stops the computation and propagates.

    Returns
    -------
    BendingResult

    Raises
    ------
    KinkNotReached
        If nothing kinks before the surface strain reaches ``settings.max_strain``.
    """
    if (thickness is None) == (layup is None):
        raise ValueError("give exactly one of thickness (UD) or layup")
    if layup is not None:
        layup = tuple((float(a), float(t)) for a, t in layup)
        if not layup or any(t <= 0 for _, t in layup):
            raise ValueError("layup needs at least one ply, every thickness positive")
        h = float(sum(t for _, t in layup))
    else:
        h = float(thickness)
        if h <= 0:
            raise ValueError(f"thickness must be positive, got {thickness}")

    ply = KinkPly.from_material(m)
    n = settings.n_nodes
    z = np.linspace(0.0, h, n)
    dx = float(z[1] - z[0])
    phi = np.full(n, np.deg2rad(phi0))
    theta = np.zeros(n) if layup is None else _angles(z, layup)

    def kernel(w):
        if layup is None:
            return ud_kernel(ply, phi, float(w), dx, _BC)
        return ply_kernel(ply, theta, phi, float(w), dx, _BC)

    eps_max = settings.max_strain
    kaps = np.linspace(2 * eps_max / h / settings.n_kappa, 2 * eps_max / h, settings.n_kappa)
    r = multi_w_bending_march(
        z,
        dx,
        [kernel(w) for w in settings.w_grid()],
        kaps,
        eps_max,
        1e-6 * np.ones(n),
        progress=progress,
    )
    if r is None:
        raise KinkNotReached(f"no kink below a surface strain of {eps_max}")
    ker = kernel(r["w"])
    sig, g = r["sig"], r["g"]
    _, mode = sl_lowest(ker.alpha, ker.gt(g) + ker.fib + sig, dx, bc=_BC, want_mode=True)
    if _cos4(theta[0]) > 1.0 - 1e-12:
        eps_f = -float(fibre_strain(ply, -float(sig[0]), phi[0] + g[0]))
    else:
        eps_f = float("nan")
    return BendingResult(
        phi0=float(phi0),
        thickness=h,
        layup=layup,
        kappa=float(r["kap"]),
        stress_s=float(sig[0]),
        strain_s=-float(r["eps_c"]),
        fiber_strain_s=eps_f,
        neutral_axis=float(r["zn"]),
        mode_length=float(r["w"]),
        depth=z,
        angle=theta,
        stress=np.asarray(sig, float),
        gamma=np.asarray(g, float),
        mode=np.abs(np.asarray(mode, float)),
        curvature=np.asarray(r["kaps"], float),
        moment=np.asarray(r["moments"], float),
    )
