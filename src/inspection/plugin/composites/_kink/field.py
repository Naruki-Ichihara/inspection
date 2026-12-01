"""The base-state rotation field: equilibrium, its Jacobian and the Newton solve.

One solver, :func:`solve_ply_field`, on a residual in STRESS units::

    R(theta, g) + fib g - alpha g'' - sigma_x (phi0 + g) = 0
    fib = pi^2 X_FIB cos^4(theta) / w^2,   alpha = S w^2 / pi^2

with ``sigma_x = (eps_t - e_geo) / A(psi)`` on aligned plies (``psi = phi0 + g``,
``e_geo = phi0 g + g^2/2``) and ``E_x(theta) eps_t`` on off-axis plies. The stress form is
regular at ``psi = 0`` (the strain form has a pole there). Linearising at fixed sigma_x
gives ``-alpha dg'' + (G^t + fib - sigma_x) dg = 0``, the operator of
:func:`~.stability.sl_lowest`, so a singular Jacobian and ``lam_min = 0`` are the same
event: the load limit point. :func:`solve_gamma_field` is the aligned (UD) entry point.
"""

import numpy as np
from scipy.linalg import solve_banded

from ..shear import tangent_modulus, tau_from_gamma
from .ply import KinkPly
from .transforms import _cos4, ex_axial, shear_resist, stability_stiffness


def _d2(g, dx, bc):
    """g'' with Neumann (ghost node) or Dirichlet (g = 0 outside) at each face."""
    out = np.empty_like(g)
    out[1:-1] = (g[2:] - 2.0 * g[1:-1] + g[:-2]) / dx**2
    lo, hi = bc
    out[0] = (2.0 * (g[1] - g[0]) if lo == "neumann" else (g[1] - 2.0 * g[0])) / dx**2
    out[-1] = (2.0 * (g[-2] - g[-1]) if hi == "neumann" else (g[-2] - 2.0 * g[-1])) / dx**2
    return out


def geo_shortening(g, phi0):
    """Axial shortening from rotating the fibres from phi0 to psi = phi0 + g:
    ``(psi^2 - phi0^2) / 2 = phi0 g + g^2 / 2``."""
    return g * (phi0 + 0.5 * g)


def _d2_row_coeffs(n, dx, bc):
    """Per-row stencil coefficients of _d2: (c_lo, c_diag, c_hi)."""
    inv = 1.0 / dx**2
    c_lo = np.full(n, inv)
    c_di = np.full(n, -2.0 * inv)
    c_hi = np.full(n, inv)
    lo, hi = bc
    c_lo[0] = 0.0
    c_hi[0] = (2.0 if lo == "neumann" else 1.0) * inv
    c_hi[-1] = 0.0
    c_lo[-1] = (2.0 if hi == "neumann" else 1.0) * inv
    return c_lo, c_di, c_hi


def _E_sec(mat: KinkPly, eps_f):
    """Secant fibre-direction modulus at fibre strain eps_f (> 0 compressive):
    ``E1 - alpha_c eps_f`` in compression, ``E1 + beta_t |eps_f|`` in tension."""
    if not (mat.alpha_c or mat.beta_t) or eps_f is None:
        return mat.E1
    return mat.E1 - mat.alpha_c * np.maximum(eps_f, 0.0) + mat.beta_t * np.maximum(-eps_f, 0.0)


def _A_axial(mat: KinkPly, psi, eps_f=None):
    """Axial compliance of the rotated ply, ``1/E_s + psi^4/E2 - 2 nu12 psi^2/E1``."""
    return 1.0 / _E_sec(mat, eps_f) + psi**4 / mat.E2 - 2.0 * mat.nu12 * psi**2 / mat.E1


def _Ap_axial(mat: KinkPly, psi):
    """dA/dpsi at fixed fibre strain."""
    return 4.0 * psi**3 / mat.E2 - 4.0 * mat.nu12 * psi / mat.E1


def _dA_deps(mat: KinkPly, eps_f):
    """dA/d(eps_f) = d(1/E_s)/d(eps_f)."""
    if not (mat.alpha_c or mat.beta_t):
        return 0.0
    return np.where(eps_f > 0.0, mat.alpha_c, mat.beta_t) / _E_sec(mat, eps_f) ** 2


def fibre_strain(mat: KinkPly, sig, psi):
    """``eps_f = sig A(psi, eps_f)`` solved for eps_f at a given stress (magnitudes)."""
    eps_f = sig * _A_axial(mat, psi)
    if mat.alpha_c or mat.beta_t:
        for _ in range(30):
            eps_f = sig * _A_axial(mat, psi, eps_f)
    return eps_f


def gamma_state(mat: KinkPly, g, phi0, w, dx, bc):
    """Post-solve map of an aligned field: (eps, sigma_x), both compressive magnitudes.

    ``sigma_x = S_tot / psi`` with ``S_tot = tau(g) + fib g - alpha g''``; requires psi > 0.
    """
    fib = np.pi**2 * mat.X_FIB / w**2
    alpha = mat.S_mode * w**2 / np.pi**2
    tau = tau_from_gamma(mat.law, np.maximum(g, 0.0))
    s_tot = tau + fib * g - alpha * _d2(g, dx, bc)
    psi = phi0 + g
    sig = s_tot / psi
    eps = fibre_strain(mat, sig, psi) + geo_shortening(g, phi0)
    return eps, sig


def ply_field_residual(mat: KinkPly, g, theta, phi0, eps_t, w, dx, bc, active=None):
    """Equilibrium residual (stress units) of the rotation field, and sigma_x."""
    c4 = _cos4(theta)
    fib = (np.pi**2 * mat.X_FIB / w**2) * c4
    alpha = mat.S_mode * w**2 / np.pi**2
    psi = phi0 + g
    aligned = c4 > 1.0 - 1e-12
    eps_f = eps_t - geo_shortening(g, phi0)
    sig = np.where(aligned, eps_f / _A_axial(mat, psi, eps_f), ex_axial(mat, theta) * eps_t)
    resid = shear_resist(mat, theta, g) + fib * g - alpha * _d2(g, dx, bc) - sig * psi
    if active is not None:
        resid = np.where(active, resid, g)
    return resid, sig


def _ply_field_jacobian(mat: KinkPly, g, theta, phi0, eps_t, w, dx, bc, active=None):
    """Closed-form tridiagonal Jacobian of :func:`ply_field_residual` (banded form)."""
    n = g.size
    c4 = _cos4(theta)
    fib = (np.pi**2 * mat.X_FIB / w**2) * c4
    alpha = mat.S_mode * w**2 / np.pi**2
    psi = phi0 + g
    gt = tangent_modulus(mat.law, tau_from_gamma(mat.law, g))
    dR = stability_stiffness(mat, theta, gt)
    eps_f = eps_t - geo_shortening(g, phi0)
    A = _A_axial(mat, psi, eps_f)
    Ap = _Ap_axial(mat, psi) - _dA_deps(mat, eps_f) * psi
    aligned = c4 > 1.0 - 1e-12
    d_sp = np.where(
        aligned, ((eps_f - psi**2) * A - psi * eps_f * Ap) / A**2, ex_axial(mat, theta) * eps_t
    )
    c_lo, c_di, c_hi = _d2_row_coeffs(n, dx, bc)
    diag = dR + fib - alpha * c_di - d_sp
    upper = -alpha * c_hi
    lower = -alpha * c_lo
    if active is not None:
        diag = np.where(active, diag, 1.0)
        upper = np.where(active, upper, 0.0)
        lower = np.where(active, lower, 0.0)
    ab = np.zeros((3, n))
    ab[1, :] = diag
    ab[0, 1:] = upper[:-1]
    ab[2, :-1] = lower[1:]
    return ab


def solve_ply_field(
    mat: KinkPly,
    g0,
    theta,
    phi0,
    eps_t,
    w,
    dx,
    bc=("neumann", "neumann"),
    tol=1e-10,
    signed=False,
    active=None,
):
    """Newton solve of the rotation field at an imposed compressive strain ``eps_t >= 0``.

    ``tol`` is relative to the stress scale ``E_x eps_t``. The step is capped at 0.02 rad
    (no line search: the residual is legitimately non-monotone here). ``signed=False``
    floors gamma at 0. Returns (g, converged).
    """
    g = np.asarray(g0, float).copy()
    if not signed:
        g = np.maximum(g, 0.0)
    scale = max(float(np.max(np.abs(ex_axial(mat, theta) * eps_t))), 1.0)
    for _ in range(60):
        f, _ = ply_field_residual(mat, g, theta, phi0, eps_t, w, dx, bc, active)
        if np.max(np.abs(f)) < tol * scale:
            return g, True
        ab = _ply_field_jacobian(mat, g, theta, phi0, eps_t, w, dx, bc, active)
        try:
            dg = solve_banded((1, 1), ab, -f)
        except Exception:
            return g, False
        if not np.all(np.isfinite(dg)):
            return g, False
        s = min(1.0, 0.02 / max(np.max(np.abs(dg)), 1e-30))
        g = g + s * dg
        if not signed:
            g = np.maximum(g, 0.0)
    f, _ = ply_field_residual(mat, g, theta, phi0, eps_t, w, dx, bc, active)
    return g, bool(np.max(np.abs(f)) < 1e-7 * scale)


def solve_gamma_field(mat: KinkPly, eps_t, phi0, w, dx, g0, bc=("neumann", "neumann"), tol=1e-10):
    """Aligned (theta = 0) rotation field, gamma floored at 0: the UD entry point."""
    return solve_ply_field(
        mat, g0, np.zeros_like(np.asarray(phi0, float)), phi0, eps_t, w, dx, bc=bc, tol=tol
    )
