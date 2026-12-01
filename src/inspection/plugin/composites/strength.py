"""Compressive strength from the distribution of fibre misalignment.

For each misalignment angle ``theta`` on a grid, the kinking response of a ply with that
initial misalignment is traced along the shear law:

.. math::

    \\sigma(\\tau) = \\frac{\\tau}{\\theta + \\gamma(\\tau)}, \\qquad
    \\varepsilon = \\sigma\\,\\left[\\frac{1}{E_s} + \\frac{(\\theta+\\gamma)^4}{E_2}
    + \\left(\\frac{1}{G_\\text{sec}} - \\frac{2\\nu_{12}}{E_1}\\right)(\\theta+\\gamma)^2\\right]

with the Ramberg-Osgood law ``gamma(tau)``, its secant modulus ``G_sec = tau/gamma`` and the
secant fibre compliance ``1/E_s`` of the softening fibre, ``sigma = (E1 - alpha_c e_f) e_f``.
The curves are resampled on a common strain grid, weighted by the probability of each
angle and summed; the GLOBAL maximum of the sum is the compressive strength (the summed
curve can ripple near its top, and the first local maximum would depend on the grid).

The probability of the grid angle ``theta_i`` is that of ``|theta|`` in the centred bin
``[theta_i - d/2, theta_i + d/2)`` (``[0, d/2)`` at ``theta = 0``), ``d`` the angle step.
It comes either from measured angles (:func:`from_angles`, e.g. the output of
:mod:`inspection.orientation`) or from a Gaussian (:func:`from_gaussian`).

Conventions: tension positive (the strength and the curve are negative), strains as
fractions, MPa, angles in degrees.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import argrelmax, argrelmin
from scipy.stats import norm

from .material import Material
from .shear import gamma_from_tau

__all__ = ["Settings", "StrengthResult", "from_angles", "from_gaussian"]

_MIN_PROBABILITY = 0.999


@dataclass(frozen=True, slots=True)
class Settings:
    """Discretisation."""

    max_shear_stress: float = 200.0
    """Upper end of the shear-stress grid (MPa). Must reach past the point where every
    curve's strain turns back up (about 150 MPa for IM7/8552)."""
    shear_stress_step: float = 0.01
    """Shear-stress step (MPa). The strain grid has as many points as this grid."""
    max_strain: float = 0.02
    """Upper end of the strain grid (compressive magnitude)."""
    max_angle: float = 20.0
    """Upper end of the misalignment grid (deg)."""
    angle_step: float = 0.1
    """Misalignment step (deg); also the probability bin width."""

    def angles(self) -> np.ndarray:
        """The misalignment grid (deg)."""
        return np.linspace(0.0, self.max_angle, int(self.max_angle / self.angle_step) + 1)


@dataclass(frozen=True, slots=True)
class StrengthResult:
    """Compressive strength from a misalignment distribution (tension positive)."""

    strength: float
    """Peak of the summed stress (MPa, negative)."""
    ultimate_strain: float
    """Strain at the peak (negative)."""
    stress: np.ndarray = field(repr=False)
    """Summed stress on the strain grid (MPa, negative)."""
    strain: np.ndarray = field(repr=False)
    """The strain grid (negative)."""
    angles: np.ndarray = field(repr=False)
    """Misalignment grid (deg)."""
    weights: np.ndarray = field(repr=False)
    """Probability of each grid angle."""


def _curves(m: Material, s: Settings) -> tuple[np.ndarray, np.ndarray]:
    """Per-angle stress on the common strain grid: (stress[angle, strain], strain grid)."""
    ply, law = m.ply, m.shear_law
    tau = np.linspace(0.0, s.max_shear_stress, int(s.max_shear_stress / s.shear_stress_step) + 1)
    gam = gamma_from_tau(law, tau)
    with np.errstate(divide="ignore", invalid="ignore"):
        g_sec = tau / gam
    g_sec[0] = law.G12
    theta = s.angles()

    stress = np.empty((theta.size, tau.size))
    compliance = np.empty_like(stress)
    for i, t in enumerate(np.deg2rad(theta)):
        with np.errstate(divide="ignore", invalid="ignore"):
            sig = tau / (t + gam)
        stress[i] = sig
        compliance[i] = _axial_compliance(t, gam, g_sec, ply, sig)

    # theta = 0: the 0/0 sample at tau = 0 takes the curve's maximum
    np.nan_to_num(stress[0, :], copy=False)
    stress[0, 0] = np.max(stress[0, :])
    strain = stress * compliance

    grid = np.linspace(0.0, s.max_strain, tau.size)
    out = np.empty_like(stress)
    # theta = 0: linear up to the peak, extrapolated beyond
    peak = np.max(stress[0, :])
    f = interp1d(
        [0.0, strain[0, np.argmax(stress[0, :])]],
        [0.0, peak],
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
    )
    out[0] = f(grid)
    for i in range(1, theta.size):
        imax = argrelmax(strain[i, :])[0]
        imin = argrelmin(strain[i, :])[0]
        if len(imax) and not len(imin):
            raise ValueError(
                f"at {theta[i]:g} deg the strain turns back and does not recover below "
                f"{s.max_shear_stress:g} MPa shear stress; raise Settings.max_shear_stress"
            )
        if len(imax) == 0:
            f = interp1d(
                strain[i], stress[i], kind="linear", bounds_error=False, fill_value="extrapolate"
            )
            out[i] = f(grid)
        else:  # the strain turns back (snap-back): pre-peak branch, then post-turn branch
            left = interp1d(
                strain[i, : imax[0]],
                stress[i, : imax[0]],
                kind="linear",
                bounds_error=False,
                fill_value="extrapolate",
            )
            right = interp1d(
                strain[i, imin[0] :],
                stress[i, imin[0] :],
                kind="linear",
                bounds_error=False,
                fill_value="extrapolate",
            )
            turn = strain[i, imax[0]]
            out[i] = np.where(grid <= turn, left(grid), right(grid))
    return out, grid


def _axial_compliance(theta, gam, g_sec, ply, sigma):
    psi2 = (theta + gam) ** 2
    s = np.nan_to_num(np.asarray(sigma, float), nan=0.0)
    if ply.alpha_c:
        fibre = 2.0 / (
            ply.E1 + np.sqrt(np.maximum(ply.E1**2 - 4.0 * ply.alpha_c * np.maximum(s, 0.0), 0.0))
        )
    else:
        fibre = 1.0 / ply.E1
    return fibre + psi2**2 / ply.E2 + (1.0 / g_sec - 2.0 * ply.nu12 / ply.E1) * psi2


def _result(m: Material, s: Settings, weights: np.ndarray) -> StrengthResult:
    total = float(np.sum(weights))
    if total < _MIN_PROBABILITY:
        raise ValueError(
            f"only {total:.4f} of the misalignment distribution lies within 0-{s.max_angle} deg; "
            "raise Settings.max_angle"
        )
    curves, grid = _curves(m, s)
    summed = weights @ curves
    k = int(np.argmax(summed))
    return StrengthResult(
        strength=-float(summed[k]),
        ultimate_strain=-float(grid[k]),
        stress=-summed,
        strain=-grid,
        angles=s.angles(),
        weights=weights,
    )


def from_angles(m: Material, angles, mask=None, settings: Settings = Settings()) -> StrengthResult:
    """Compressive strength from measured misalignment angles.

    Parameters
    ----------
    m
        Material.
    angles
        Misalignment angles (deg), any shape: e.g. the angle to the mean fibre direction
        from :func:`inspection.orientation.angle_to`. Signed angles are allowed; the response
        depends on ``|theta|`` only.
    mask
        Optional boolean array of ``angles``' shape: the voxels to include.
    settings
        Discretisation.

    Returns
    -------
    StrengthResult

    Raises
    ------
    ValueError
        If less than 99.9 % of the angles lie within ``settings.max_angle``.
    """
    a = np.abs(np.asarray(angles, dtype=np.float64))
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != a.shape:
            raise ValueError(f"mask shape {mask.shape} != angles shape {a.shape}")
        a = a[mask]
    a = a.ravel()
    if a.size == 0:
        raise ValueError("no angles")
    theta = settings.angles()
    d = settings.angle_step
    edges = np.concatenate([[0.0], theta + 0.5 * d])
    counts, _ = np.histogram(a, bins=edges)
    return _result(m, settings, counts / a.size)


def from_gaussian(
    m: Material, mean: float, std: float, settings: Settings = Settings()
) -> StrengthResult:
    """Compressive strength for a Gaussian misalignment distribution.

    Both signs of ``theta`` count: the probability of a grid angle is that of the bins at
    ``+theta`` and ``-theta``.

    Parameters
    ----------
    m
        Material.
    mean, std
        Mean and standard deviation of the misalignment (deg). ``std = 0`` puts the whole
        probability on the grid angle nearest ``|mean|``.
    settings
        Discretisation.

    Returns
    -------
    StrengthResult

    Raises
    ------
    ValueError
        If less than 99.9 % of the distribution lies within ``settings.max_angle``.
    """
    theta = settings.angles()
    d = settings.angle_step
    if std < 0:
        raise ValueError(f"std must be non-negative, got {std}")
    if std == 0:
        w = np.zeros(theta.size)
        w[int(np.argmin(np.abs(theta - abs(mean))))] = 1.0
        return _result(m, settings, w)
    mu, sd = np.deg2rad(mean), np.deg2rad(std)

    def p(lo, hi):
        return norm.cdf(np.deg2rad(hi), mu, sd) - norm.cdf(np.deg2rad(lo), mu, sd)

    w = p(theta - 0.5 * d, theta + 0.5 * d) + p(-theta - 0.5 * d, -theta + 0.5 * d)
    w[0] = p(-0.5 * d, 0.5 * d)
    return _result(m, settings, w)
