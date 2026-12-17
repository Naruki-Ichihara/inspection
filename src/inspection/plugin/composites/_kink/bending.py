"""Curvature and strain marches: the driver that turns the field solver into a strength.

UD and laminate bending differ in four places only (the field solver, the stability
stiffness, the tension-side axial modulus and the fibre-bending term), packed into a
:class:`BendingKernel` (:func:`ud_kernel`, :func:`ply_kernel`). Plane sections, the
neutral-axis secant, the march and the limit-point refinement are shared.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import simpson
from scipy.optimize import brentq

from ..shear import tangent_modulus, tau_from_gamma
from .field import (
    _A_axial,
    gamma_state,
    geo_shortening,
    ply_field_residual,
    solve_gamma_field,
    solve_ply_field,
)
from .ply import KinkPly
from .stability import sl_lowest
from .transforms import _cos4, ex_axial, fib_term, shear_resist, stability_stiffness


@dataclass(frozen=True)
class BendingKernel:
    """The layup-dependent half of a curvature march.

    solve(eps_t, g0) -> (gamma, sigma_mag, ok); gt(gamma) -> stability stiffness per node;
    E_ten tension-side modulus; fib fibre-bending term; alpha = S w^2/pi^2; beta_ten tension
    stiffening of the aligned plies.
    """

    solve: object
    gt: object
    E_ten: object
    fib: object
    alpha: float
    bc: tuple
    w: float = float("nan")
    beta_ten: object = 0.0


def ud_kernel(mat: KinkPly, phi0, w, dx, bc):
    """Bending kernel for a UD ply (theta = 0 everywhere), gamma >= 0."""

    def _solve(eps_t, g0):
        g, ok = solve_gamma_field(mat, eps_t, phi0, w, dx, g0, bc=bc)
        _, sig_mag = gamma_state(mat, g, phi0, w, dx, bc)
        return g, sig_mag, ok

    def _gt(g):
        return tangent_modulus(mat.law, tau_from_gamma(mat.law, np.maximum(g, 0.0)))

    return BendingKernel(
        _solve,
        _gt,
        mat.E1,
        np.pi**2 * mat.X_FIB / w**2,
        mat.S_mode * w**2 / np.pi**2,
        bc,
        float(w),
        mat.beta_t,
    )


def ply_kernel(mat: KinkPly, theta, phi0, w, dx, bc, signed=False):
    """Bending kernel for a stack: ``theta`` is the per-node ply angle in degrees."""

    def _solve(eps_t, g0):
        g, ok = solve_ply_field(mat, g0, theta, phi0, eps_t, w, dx, bc=bc, signed=signed)
        _, sig_mag = ply_field_residual(mat, g, theta, phi0, eps_t, w, dx, bc)
        return g, sig_mag, ok

    def _gt(g):
        return stability_stiffness(mat, theta, tangent_modulus(mat.law, tau_from_gamma(mat.law, g)))

    beta_ten = np.where(_cos4(theta) > 1.0 - 1e-12, mat.beta_t, 0.0)
    return BendingKernel(
        _solve,
        _gt,
        ex_axial(mat, theta),
        fib_term(mat, theta, w),
        mat.S_mode * w**2 / np.pi**2,
        bc,
        float(w),
        beta_ten,
    )


def _refine_limit(advance, load, state, lam, step, max_steps=44, rel_floor=1e-11):
    """Walk forward from a stable state to the limit point, halving the step on failure.

    Every accepted point is a solved equilibrium, so the returned fields are the critical
    ones and lam is driven to 0 from above. ``advance(load, state) -> (ok, lam, state')``;
    a Newton failure counts as unstable (the Jacobian is singular at the limit point).
    """
    floor = rel_floor * max(abs(load), 1e-30)
    for _ in range(max_steps):
        if step <= floor:
            break
        ok, lam_try, st = advance(load + step, state)
        if ok and lam_try > 0.0:
            load, state, lam = load + step, st, lam_try
        else:
            step *= 0.5
    return load, state, lam


def _flat_weights(n, dx, bc):
    """The mass weights sl_lowest uses: dx per node, half at a Neumann face."""
    m = np.full(n, dx)
    if bc[0] == "neumann":
        m[0] = 0.5 * dx
    if bc[1] == "neumann":
        m[-1] = 0.5 * dx
    return m


def flat_state(mat: KinkPly, c, theta, phi0, eps):
    """sigma_x and the pointwise equilibrium residual for a FLAT field gamma == c."""
    psi = phi0 + c
    aligned = _cos4(theta) > 1.0 - 1e-12
    eps_f = eps - geo_shortening(c, phi0)
    sig = np.where(aligned, eps_f / _A_axial(mat, psi, eps_f), ex_axial(mat, theta) * eps)
    resid = shear_resist(mat, theta, np.full_like(phi0, float(c))) - sig * psi
    return sig, resid


def flat_march(mat: KinkPly, z, dx, theta, phi0, eps_list, bc=("neumann", "neumann")):
    """Uniform compression at the w -> infinity limit; returns the lam_min = 0 crossing.

    Valid for a phi0 that cannot localise the mode (uniform or smoothly graded): the mode
    is flat, gamma is a single scalar c found from the depth-integrated residual, and the
    criterion is the mass-weighted mean of V. No mode length exists in this limit.
    """
    n = len(z)
    m = _flat_weights(n, dx, bc)
    theta = np.broadcast_to(np.asarray(theta, float), (n,))
    phi0 = np.asarray(phi0, float)

    def _solve_c(eps, c_prev, n_ladder=48):
        """Lowest root of the depth-integrated residual, by a ladder that cannot jump the
        window between the stable and the unstable root."""

        def f(c):
            return float(np.sum(flat_state(mat, c, theta, phi0, eps)[1] * m))

        if f(0.0) > 0.0:
            return 0.0
        hi = max(2.0 * c_prev, 1e-3)
        for _ in range(40):
            lo = 0.0
            for c in np.linspace(hi / n_ladder, hi, n_ladder):
                if f(c) > 0.0:
                    return float(brentq(f, lo, c, xtol=1e-15, rtol=8.9e-16))
                lo = c
            if c_prev > 0.0:
                return None
            hi *= 1.5
        return None

    def advance(eps, state):
        c = _solve_c(eps, state[0])
        if c is None:
            return False, np.nan, None
        sig, _ = flat_state(mat, c, theta, phi0, eps)
        gt = stability_stiffness(
            mat, theta, tangent_modulus(mat.law, tau_from_gamma(mat.law, np.array([c])))
        )
        lam = float(np.sum((gt + 0.0 - sig) * m) / np.sum(m))
        return True, lam, (c, sig)

    prev, state0 = None, (0.0, None)
    for eps in eps_list:
        ok, lam, st = advance(eps, prev[1] if prev else state0)
        if (not ok) or lam <= 0.0:
            if prev is None:
                return None
            eps_c, st, lam = _refine_limit(advance, prev[0], prev[1], prev[2], eps - prev[0])
            return {"eps_c": eps_c, "gamma": st[0], "sig": -st[1], "lam": lam}
        prev = (eps, st, lam)
    return None


def bending_base_state(z, dx, kap, zn, ker: BendingKernel, g0):
    """Rotation field and SIGNED axial stress at a given curvature and neutral axis."""
    eps_signed = (z - zn) * kap
    eps_t = np.maximum(-eps_signed, 0.0)
    active = eps_signed < 0.0
    g, sig_mag, ok = ker.solve(eps_t, g0)
    sig = np.where(active, -sig_mag, (ker.E_ten + ker.beta_ten * eps_signed) * eps_signed)
    return g, sig, active, ok


def bending_neutral_axis(z, dx, kap, ker: BendingKernel, zn0, g0, iters=14):
    """z_n from axial equilibrium (int sigma_x dz = 0), field solved inside; secant method."""
    h = z[-1]
    st = {"g": g0, "last": None, "scale": 1.0}

    def force(zn):
        g, sig, active, ok = bending_base_state(z, dx, kap, zn, ker, st["g"])
        if ok:
            st["g"] = g
        st["last"] = (g, sig, active, ok)
        st["scale"] = float(simpson(np.abs(sig), x=z))
        return float(simpson(sig, x=z))

    def clip(v):
        return min(max(v, 0.02 * h), 0.98 * h)

    z0 = clip(zn0)
    f0 = force(z0)
    tol = 1e-9 * max(st["scale"], 1.0)
    if abs(f0) < tol:
        return z0, st["last"]
    z1 = clip(z0 + 0.005 * h)
    f1 = force(z1)
    for _ in range(iters):
        if abs(f1) < tol or f1 == f0:
            break
        z2 = clip(z1 - f1 * (z1 - z0) / (f1 - f0))
        z0, f0 = z1, f1
        z1 = z2
        f1 = force(z1)
    if st["last"] is None or not st["last"][3]:
        return None
    return z1, st["last"]


def multi_w_bending_march(z, dx, kernels, kappas, max_eps, g0=None, progress=None):
    """Curvature march over all mode lengths at once; stop at the first to go unstable.

    ``progress(done, total)`` is called after each curvature step (``total`` the steps up
    to ``max_eps``; the march usually stops well before); an exception raised in it stops
    the march and propagates.

    The specimen fails at the lowest load at which ANY mode is unstable; w* is the argmin
    at the crossing. A width whose base state fails to solve has reached its own limit
    point and stops the march (it is not dropped). Returns a dict, or None if no mode goes
    unstable before the surface strain reaches ``max_eps``. Its ``"kaps"`` and
    ``"moments"`` are the curvature history of the critical width up to the kink, the
    moment that of the axial stress about the neutral axis, per unit width, both from 0.
    """
    n = len(z)

    def moments(st):
        return np.asarray(
            [simpson(sig * (z - zn), x=z) for zn, sig in zip(st[1], st[2], strict=True)], float
        )

    base = np.full(n, 1e-6) if g0 is None else np.asarray(g0, float)

    def advance(kap, state):
        gs, zns, sigs, lams = [], [], [], []
        for i, ker in enumerate(kernels):
            out = bending_neutral_axis(z, dx, kap, ker, state[1][i], state[0][i])
            if out is None:
                return False, np.nan, None
            zn, (g, sig, active, ok) = out
            if not ok:
                return False, np.nan, None
            gs.append(g)
            zns.append(zn)
            sigs.append(sig)
            lams.append(sl_lowest(ker.alpha, ker.gt(g) + ker.fib + sig, dx, bc=ker.bc))
        return True, float(np.min(lams)), (gs, zns, sigs, np.asarray(lams, float))

    history = [(0.0, np.zeros(len(kernels)))]

    def report(kap, st, lam):
        i = int(np.argmin(st[3]))
        hist = [*history, (kap, moments(st))]
        return {
            "kaps": np.asarray([k for k, _ in hist], float),
            "moments": np.asarray([mo[i] for _, mo in hist], float),
            "eps_c": st[1][i] * kap,
            "kap": kap,
            "g": st[0][i],
            "sig": st[2][i],
            "zn": st[1][i],
            "w": kernels[i].w,
            "lam": lam,
        }

    prev = None
    state0 = ([base.copy() for _ in kernels], [0.5 * z[-1] for _ in kernels])
    for step, kap in enumerate(kappas, start=1):
        ok, lam, st = advance(kap, prev[1] if prev else state0)
        if progress is not None:
            progress(step, len(kappas))
        if (not ok) or lam <= 0.0:
            if prev is None:
                return None
            kap_c, st, lam = _refine_limit(advance, prev[0], prev[1], prev[2], kap - prev[0])
            return report(kap_c, st, lam)
        i_min = int(np.argmin(st[3]))
        if st[1][i_min] * kap >= max_eps:
            return None
        prev = (kap, st, lam)
        history.append((kap, moments(st)))
    return None
