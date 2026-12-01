"""The through-thickness stability eigenproblem.

The failure criterion of the model is ``sl_lowest(...) <= 0``: the lowest eigenvalue of the
linearisation about the base state, which vanishes exactly at the load limit point.
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal


def sl_lowest(alpha, v, dx, bc=("neumann", "neumann"), want_mode=False):
    """Lowest eigenvalue (and optionally the mode) of ``-(alpha A')' + V A = lambda A``.

    alpha : nodal out-of-plane conductance ``S w^2 / pi^2`` (scalar or length-N array)
    v     : nodal potential (length N)
    bc    : (low face, high face), each ``"neumann"`` (free: node kept, half mass) or
            ``"dirichlet"`` (clamped: node dropped). A free surface is Neumann, the
            natural boundary condition of the variational problem.

    Faces use the harmonic mean of adjacent alpha. Returns lam, or (lam, mode) with the
    mode full length N, normalised to max 1.
    """
    v = np.asarray(v, float)
    N = v.size
    alpha = np.broadcast_to(np.asarray(alpha, float), (N,))
    af = 2.0 / (1.0 / alpha[:-1] + 1.0 / alpha[1:])  # face conductance, af[j] = face(j, j+1)
    lo, hi = bc
    i0 = 0 if lo == "neumann" else 1
    i1 = N - 1 if hi == "neumann" else N - 2
    idx = np.arange(i0, i1 + 1)
    n = idx.size

    mass = np.full(n, dx)
    if lo == "neumann":
        mass[0] = 0.5 * dx
    if hi == "neumann":
        mass[-1] = 0.5 * dx

    left = np.where(idx >= 1, af[np.clip(idx - 1, 0, N - 2)], 0.0)
    right = np.where(idx <= N - 2, af[np.clip(idx, 0, N - 2)], 0.0)
    d = (left + right) / dx + v[idx] * mass
    off = -af[idx[:-1]] / dx

    td = d / mass
    to = off / np.sqrt(mass[:-1] * mass[1:])
    if not want_mode:
        return float(
            eigh_tridiagonal(td, to, select="i", select_range=(0, 0), eigvals_only=True)[0]
        )
    val, vec = eigh_tridiagonal(td, to, select="i", select_range=(0, 0))
    mode = np.zeros(N)
    mode[idx] = np.abs(vec[:, 0]) / np.sqrt(mass)
    return float(val[0]), mode / max(mode.max(), 1e-30)
