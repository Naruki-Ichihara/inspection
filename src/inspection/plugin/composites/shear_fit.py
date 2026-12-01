"""Ramberg-Osgood shear law from a measured shear stress-strain curve.

Only ``G``, ``n`` and ``A = K / tau_y**n`` are identifiable from a curve; ``tau_y`` is then
fixed by convention: by default the 0.7-secant one, where the secant modulus at
``tau_y`` is ``0.7 G`` (and ``K = 3 gamma_y / 7`` with ``gamma_y = tau_y / G``).

**G is measured, never fitted.** Fitting G jointly with K and n lets the knee (many points,
large strains) override the elastic region (few points, small strains) and can put G
below the measured secant modulus, which the law forbids. So G comes first, from an
elastic window chosen with :func:`secant_modulus_profile`, and only ``A`` and ``n`` are
fitted.

Typical use::

    strain, stress = load_shear_curve("resin.csv")
    print(secant_modulus_profile(strain, stress))     # where is the secant modulus flat?
    fit = fit_ramberg_osgood(strain, stress, elastic_window=(5.0, 14.0))
    fit.law                                           # ShearLaw
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .material import ShearLaw

__all__ = [
    "ModulusFit",
    "ShearFit",
    "estimate_shear_modulus",
    "fit_ramberg_osgood",
    "load_shear_curve",
    "secant_modulus_profile",
]

logger = logging.getLogger(__name__)

_STRAIN_HINTS = ("strain", "gamma", "γ", "ひずみ", "歪")
_STRESS_HINTS = ("stress", "tau", "τ", "応力")


@dataclass(frozen=True, slots=True)
class ModulusFit:
    """Elastic shear modulus measured over a window of the curve."""

    shear_modulus: float
    """G (MPa), from the slope of the straight line through the window."""
    intercept: float
    """Strain offset of that line at zero stress (the test's toe); 0 without intercept."""
    r_squared: float
    """Coefficient of determination of the straight line."""
    n_points: int
    """Points inside the window."""
    stress_range: tuple[float, float]
    """``(min, max)`` stress spanned (MPa)."""
    strain_range: tuple[float, float]
    """``(min, max)`` strain spanned."""
    secant_span: float
    """``1 - min(tau/gamma) / max(tau/gamma)`` over the window; large means it reaches
    into the knee and G comes out low."""


@dataclass(frozen=True, slots=True)
class ShearFit:
    """Result of :func:`fit_ramberg_osgood`."""

    law: ShearLaw
    """The fitted law."""
    plastic_coefficient: float
    """``A = K / tau_y**n``, the combination the data constrain."""
    convention: str
    """How ``tau_y`` was chosen: ``"0.7-secant"`` (or another ratio) or ``"explicit"``."""
    secant_ratio: float
    """``G_sec / G`` at ``tau = tau_y``; exactly the convention's ratio unless explicit."""
    rmse: float
    """Root-mean-square residual, in strain."""
    r_squared: float
    """Coefficient of determination, in strain."""
    stress_range: tuple[float, float]
    """``(min, max)`` stress fitted (MPa); the law is not constrained outside it."""
    n_points: int
    """Points used for K and n."""
    modulus_source: str
    """``"window"`` (measured) or ``"supplied"``."""
    modulus_fit: ModulusFit | None
    """The window fit G came from, or ``None`` when G was supplied."""


def _sniff_delimiter(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t ").delimiter
    except csv.Error:
        return ","


def _pick_column(header: Sequence[str], hints: Sequence[str]) -> int | None:
    for i, cell in enumerate(header):
        low = cell.strip().lower()
        if any(h in low for h in hints):
            return i
    return None


def load_shear_curve(
    path: str | Path,
    strain_column: int | str | None = None,
    stress_column: int | str | None = None,
    strain_unit: str | None = None,
    delimiter: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a shear stress-strain curve from a CSV file.

    The delimiter and a header row are detected. With a header, columns are matched by
    name (``strain``/``gamma``/``ひずみ`` and ``stress``/``tau``/``応力``); without one the
    first two columns are strain, then stress. Lines that are not numeric (e.g. ``#``
    comments) are skipped.

    Parameters
    ----------
    path
        CSV file.
    strain_column, stress_column
        Column by 0-based index or header name. Default: detected.
    strain_unit
        ``"fraction"`` or ``"percent"``. Default: percent if the peak strain exceeds 1.5.
    delimiter
        Field delimiter. Default: detected.

    Returns
    -------
    tuple of numpy.ndarray
        ``(shear_strain, shear_stress)``, stress in MPa, in FILE ORDER (acquisition
        order, which :func:`fit_ramberg_osgood` uses to drop a post-peak tail), with
        non-numeric and non-positive rows dropped.

    Raises
    ------
    ValueError
        If a named column is absent or fewer than three usable points remain.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    rows = list(csv.reader(text.splitlines(), delimiter=delimiter or _sniff_delimiter(text[:4096])))
    rows = [r for r in rows if any(cell.strip() for cell in r)]
    if not rows:
        raise ValueError(f"{path} contains no data")

    def numeric(row):
        try:
            [float(c) for c in row[:2]]
            return True
        except (ValueError, IndexError):
            return False

    header = None if numeric(rows[0]) else [c.strip() for c in rows[0]]
    body = rows if header is None else rows[1:]

    def resolve(spec, hints, fallback):
        if isinstance(spec, int):
            return spec
        if isinstance(spec, str):
            if header is None:
                raise ValueError(f"{path} has no header row; column {spec!r} cannot be found")
            for i, cell in enumerate(header):
                if cell.strip().lower() == spec.strip().lower():
                    return i
            raise ValueError(f"column {spec!r} not in {path} header: {header}")
        if header is not None:
            found = _pick_column(header, hints)
            if found is not None:
                return found
        return fallback

    i_strain = resolve(strain_column, _STRAIN_HINTS, 0)
    i_stress = resolve(stress_column, _STRESS_HINTS, 1)
    if i_strain == i_stress:
        raise ValueError(f"strain and stress resolved to the same column ({i_strain})")

    strain, stress = [], []
    for row in body:
        try:
            g, t = float(row[i_strain]), float(row[i_stress])
        except (ValueError, IndexError):
            continue
        if np.isfinite(g) and np.isfinite(t):
            strain.append(g)
            stress.append(t)
    strain = np.asarray(strain, dtype=float)
    stress = np.asarray(stress, dtype=float)

    if strain_unit is None:
        strain_unit = "percent" if strain.size and np.max(np.abs(strain)) > 1.5 else "fraction"
        if strain_unit == "percent":
            logger.warning("%s: peak strain exceeds 1.5, reading strain as percent", path.name)
    if strain_unit == "percent":
        strain = strain / 100.0
    elif strain_unit != "fraction":
        raise ValueError(f"strain_unit must be 'fraction' or 'percent', got {strain_unit!r}")

    keep = (strain > 0) & (stress > 0)
    strain, stress = strain[keep], stress[keep]
    if strain.size < 3:
        raise ValueError(f"{path} yielded {strain.size} usable point(s); at least 3 are needed")
    return strain, stress


def estimate_shear_modulus(
    shear_strain,
    shear_stress,
    min_stress: float | None = None,
    max_stress: float | None = None,
    min_strain: float | None = None,
    max_strain: float | None = None,
    fit_intercept: bool = True,
) -> ModulusFit:
    """Measure G on an elastic window, the way a chord modulus is taken.

    The line is fitted as strain against stress (the orientation of the law), so the
    slope is ``1/G`` and the intercept a strain offset.

    Parameters
    ----------
    shear_strain, shear_stress
        Measured curve, 1-D, stress in MPa.
    min_stress, max_stress
        Window by stress (MPa): above the toe, below the knee.
    min_strain, max_strain
        Window by strain, instead of or as well as stress.
    fit_intercept
        Allow a strain offset so a toe does not tilt the line.

    Returns
    -------
    ModulusFit

    Raises
    ------
    ValueError
        If too few points fall in the window or the slope is not positive.
    """
    gamma = np.asarray(shear_strain, dtype=float).ravel()
    tau = np.asarray(shear_stress, dtype=float).ravel()
    if gamma.shape != tau.shape:
        raise ValueError(f"strain and stress differ in length: {gamma.shape} vs {tau.shape}")

    keep = np.isfinite(gamma) & np.isfinite(tau)
    if min_stress is not None:
        keep &= tau >= min_stress
    if max_stress is not None:
        keep &= tau <= max_stress
    if min_strain is not None:
        keep &= gamma >= min_strain
    if max_strain is not None:
        keep &= gamma <= max_strain
    g_win, t_win = gamma[keep], tau[keep]

    needed = 3 if fit_intercept else 2
    if g_win.size < needed:
        raise ValueError(f"the elastic window holds {g_win.size} point(s); {needed} are needed")
    if fit_intercept:
        slope, intercept = np.polyfit(t_win, g_win, 1)
    else:
        slope = float(np.sum(t_win * g_win) / np.sum(t_win**2))
        intercept = 0.0
    if slope <= 0:
        raise ValueError(f"the window gives a non-positive slope ({slope:.6g}); G is undefined")

    predicted = slope * t_win + intercept
    ss_res = float(np.sum((g_win - predicted) ** 2))
    ss_tot = float(np.sum((g_win - g_win.mean()) ** 2))
    positive = g_win > 0
    secant = t_win[positive] / g_win[positive]
    span = float(1.0 - secant.min() / secant.max()) if secant.size else float("nan")
    if span > 0.05:
        logger.warning(
            "secant modulus varies by %.1f%% across the window; it likely reaches the knee",
            100 * span,
        )
    return ModulusFit(
        shear_modulus=float(1.0 / slope),
        intercept=float(intercept),
        r_squared=float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        n_points=int(g_win.size),
        stress_range=(float(t_win.min()), float(t_win.max())),
        strain_range=(float(g_win.min()), float(g_win.max())),
        secant_span=span,
    )


def secant_modulus_profile(shear_strain, shear_stress, bins: int = 12) -> str:
    """Text table of the secant modulus against stress, to choose the elastic window.

    The bands where the secant modulus is flat are the elastic region; it falls at the
    knee and scatters in the toe.

    Parameters
    ----------
    shear_strain, shear_stress
        Measured curve, 1-D, stress in MPa.
    bins
        Number of stress bands.

    Returns
    -------
    str
        A printable table.
    """
    gamma = np.asarray(shear_strain, dtype=float).ravel()
    tau = np.asarray(shear_stress, dtype=float).ravel()
    ok = np.isfinite(gamma) & np.isfinite(tau) & (gamma > 0) & (tau > 0)
    gamma, tau = gamma[ok], tau[ok]
    secant = tau / gamma
    edges = np.linspace(tau.min(), tau.max(), bins + 1)
    lines = ["  tau band [MPa]      n   secant mean      min      max   spread"]
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (tau >= lo) & (tau < hi if hi < edges[-1] else tau <= hi)
        if not m.any():
            continue
        s = secant[m]
        spread = 100 * (1 - s.min() / s.max())
        lines.append(
            f"  {lo:7.3f}-{hi:7.3f} {m.sum():5d} {s.mean():13.1f} {s.min():8.1f}"
            f" {s.max():8.1f} {spread:7.1f}%"
        )
    return "\n".join(lines)


def _powerlaw_from_plastic(tau, gamma_p):
    """Log-linear regression of ``gamma_p = A tau**n``: ``(log A, n)`` or ``None``."""
    mask = gamma_p > 0
    if mask.sum() < 3:
        return None
    n, log_a = np.polyfit(np.log(tau[mask]), np.log(gamma_p[mask]), 1)
    if not (np.isfinite(n) and np.isfinite(log_a)):
        return None
    return float(log_a), float(n)


def _tau_at_secant_ratio(g: float, a: float, n: float, ratio: float) -> float:
    """Stress where ``tau/gamma = ratio * G``: ``((1/ratio - 1) / (G A))**(1/(n-1))``."""
    return float(((1.0 / ratio - 1.0) / (g * a)) ** (1.0 / (n - 1.0)))


def fit_ramberg_osgood(
    shear_strain,
    shear_stress,
    elastic_window: tuple[float, float] | None = None,
    shear_modulus: float | None = None,
    tau_y: float | None = None,
    min_stress: float | None = None,
    max_stress: float | None = None,
    secant_ratio: float = 0.7,
    weight: str = "relative",
    fit_intercept: bool = True,
) -> ShearFit:
    """Fit ``gamma = tau/G + A tau**n`` with G taken from the elastic region.

    Parameters
    ----------
    shear_strain, shear_stress
        Measured curve, 1-D, stress in MPa, in acquisition order.
    elastic_window
        ``(min_stress, max_stress)`` (MPa) over which G is measured. Give exactly one of
        this and ``shear_modulus``.
    shear_modulus
        A known G (MPa) instead of a window.
    tau_y
        Normalising stress (MPa) to express K against. Default: the secant convention.
    min_stress, max_stress
        Limit the data used for K and n (cut the toe, or a softening tail).
    secant_ratio
        Secant ratio defining ``tau_y`` when it is not given (0.7 classically).
    weight
        ``"relative"`` (default) minimises the residual as a fraction of the measured
        strain, since a shear curve spans decades in strain; ``"absolute"`` in strain.
    fit_intercept
        Passed to :func:`estimate_shear_modulus`.

    Returns
    -------
    ShearFit
        ``.law`` is the fitted :class:`~inspection.plugin.composites.material.ShearLaw`.

    Raises
    ------
    ValueError
        If not exactly one of ``elastic_window`` and ``shear_modulus`` is given, fewer
        than 3 points remain, the curve shows no plastic strain, or G sits more than 5 %
        below the 98th-percentile secant modulus (window in the knee, or wrong units).
    """
    if weight not in ("relative", "absolute"):
        raise ValueError(f"weight must be 'relative' or 'absolute', got {weight!r}")
    if (elastic_window is None) == (shear_modulus is None):
        raise ValueError(
            "give exactly one of elastic_window=(min, max) or shear_modulus=G; "
            "use secant_modulus_profile() to choose the window"
        )
    gamma_all = np.asarray(shear_strain, dtype=float).ravel()
    tau_all = np.asarray(shear_stress, dtype=float).ravel()
    if gamma_all.shape != tau_all.shape:
        raise ValueError(
            f"strain and stress differ in length: {gamma_all.shape} vs {tau_all.shape}"
        )

    # step 1: G from the elastic window
    if elastic_window is not None:
        low, high = elastic_window
        if not high > low:
            raise ValueError(
                f"elastic_window must be (min, max) with max > min, got {elastic_window!r}"
            )
        modulus_fit = estimate_shear_modulus(
            gamma_all, tau_all, min_stress=low, max_stress=high, fit_intercept=fit_intercept
        )
        g_fixed = modulus_fit.shear_modulus
        modulus_source = "window"
    else:
        modulus_fit = None
        g_fixed = float(shear_modulus)
        modulus_source = "supplied"

    # step 2: K and n
    keep = np.isfinite(gamma_all) & np.isfinite(tau_all) & (gamma_all > 0) & (tau_all > 0)
    if min_stress is not None:
        keep &= tau_all >= min_stress
    if max_stress is not None:
        keep &= tau_all <= max_stress
    gamma, tau = gamma_all[keep], tau_all[keep]

    # A post-peak (softening) branch is not part of the loading curve; detected in the
    # order given, taken as acquisition order.
    peak = int(np.argmax(tau)) if tau.size else 0
    if tau.size and peak < gamma.size - 1:
        logger.info("dropping %d point(s) after the stress peak", gamma.size - peak - 1)
        gamma, tau = gamma[: peak + 1], tau[: peak + 1]
    order = np.argsort(tau)
    gamma, tau = gamma[order], tau[order]
    if gamma.size < 3:
        raise ValueError(f"need at least 3 usable points to fit K and n, got {gamma.size}")

    secant = tau / gamma
    softening = 1.0 - float(secant.min()) / float(secant.max())
    if softening < 1e-3:
        raise ValueError("the curve is linear to within 0.1 %; K and n are undetermined")

    # No secant modulus can exceed G (gamma > tau/G exactly). A small overshoot is chord
    # bias plus noise; a high quantile, not the maximum, keeps noise from firing it.
    secant_high = float(np.quantile(secant, 0.98))
    overshoot = secant_high / g_fixed - 1.0
    if overshoot > 0.05:
        raise ValueError(
            f"G={g_fixed:.6g} MPa is {100 * overshoot:.1f}% below the 98th-percentile secant "
            "modulus; the elastic window is probably in the knee, or the strain units are wrong"
        )
    if overshoot > 0.02:
        logger.warning("G is %.1f%% below the 98th-percentile secant modulus", 100 * overshoot)

    def residual_for(log_a, n):
        model = tau / g_fixed + np.exp(log_a) * tau**n
        if weight == "relative":
            return (model - gamma) / gamma
        return model - gamma

    seed = _powerlaw_from_plastic(tau, gamma - tau / g_fixed)
    if seed is None:
        raise ValueError("fewer than 3 points show positive plastic strain; K and n undetermined")
    log_a0, n0 = seed
    n0 = float(np.clip(n0, 1.0 + 1e-6, 199.0))
    result = least_squares(
        lambda p: residual_for(p[0], p[1]),
        x0=[log_a0, n0],
        bounds=([-np.inf, 1.0 + 1e-9], [np.inf, 200.0]),
        method="trf",
    )
    a_fit = float(np.exp(result.x[0]))
    n_fit = float(result.x[1])

    if tau_y is None:
        tau_y_out = _tau_at_secant_ratio(g_fixed, a_fit, n_fit, secant_ratio)
        convention = f"{secant_ratio:g}-secant"
    else:
        tau_y_out = float(tau_y)
        convention = "explicit"
    k_out = a_fit * tau_y_out**n_fit
    gamma_at_ty = tau_y_out / g_fixed + k_out

    resid = (tau / g_fixed + a_fit * tau**n_fit) - gamma
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((gamma - gamma.mean()) ** 2))
    return ShearFit(
        law=ShearLaw(G12=g_fixed, tau_y=tau_y_out, K=float(k_out), n=n_fit),
        plastic_coefficient=a_fit,
        convention=convention,
        secant_ratio=float((tau_y_out / gamma_at_ty) / g_fixed),
        rmse=float(np.sqrt(ss_res / gamma.size)),
        r_squared=float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        stress_range=(float(tau[0]), float(tau[-1])),
        n_points=int(gamma.size),
        modulus_source=modulus_source,
        modulus_fit=modulus_fit,
    )
