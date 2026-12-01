"""Effective elastic properties of a UD ply from its measured fibre directions.

Each voxel is a transversely isotropic ply whose fibre axis is the measured direction
``v``. Its stiffness ``C(v)`` (or compliance ``S(v)``) is averaged over the voxels:

* **Voigt** (uniform strain): ``<C(v)>``, an upper bound on the stiffness;
* **Reuss** (uniform stress): ``<S(v)>^-1``, a lower bound.

For a transversely isotropic tensor the average depends on the distribution only through
the orientation tensors ``a_ij = <v_i v_j>`` and ``a_ijkl = <v_i v_j v_k v_l>``
(Advani & Tucker, J. Rheol. 31 (1987) 751):

.. math::

    \\langle C_{ijkl} \\rangle = B_1 a_{ijkl}
    + B_2 (a_{ij}\\delta_{kl} + \\delta_{ij}a_{kl})
    + B_3 (a_{ik}\\delta_{jl} + a_{il}\\delta_{jk} + a_{jk}\\delta_{il} + a_{jl}\\delta_{ik})
    + B_4 \\delta_{ij}\\delta_{kl} + B_5 (\\delta_{ik}\\delta_{jl} + \\delta_{il}\\delta_{jk})

with ``B1..B5`` the invariants of the ply tensor. So the whole distribution enters
(its mean, spread, azimuthal bias and tails), but not the spatial arrangement of the
voxels. Scope: UD material with misalignment; multidirectional laminates and woven
fabrics are out of scope (the bounds become too wide, and a weave needs a tow/matrix
two-phase model).

Results are expressed in a frame of choice:

* ``"mean"`` (default): 1 = the mean fibre direction
  (:func:`inspection.orientation.mean_direction`), 2 = the ``y`` axis projected normal to
  it, 3 = 1 x 2;
* ``"array"``: 1 = ``z``, 2 = ``y``, 3 = ``x``.

The two coincide when the fibres are aligned with the slice axis. Moduli in MPa; the
initial (linear) ply constants are used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...orientation import mean_direction
from .material import Material

__all__ = ["EffectiveElastic", "ElasticResult", "from_directions"]

_VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]  # 11 22 33 23 13 12
_CHUNK = 1 << 18  # voxels per block: bounds the einsum intermediates


@dataclass(frozen=True, slots=True)
class EffectiveElastic:
    """Effective elastic constants in the result frame (MPa)."""

    stiffness: np.ndarray = field(repr=False)
    """6x6 stiffness, Voigt order 11, 22, 33, 23, 13, 12 (engineering shear strains)."""
    compliance: np.ndarray = field(repr=False)
    """6x6 compliance, same order."""
    E1: float
    E2: float
    E3: float
    G23: float
    G13: float
    G12: float
    nu12: float
    """``-S12 / S11``: contraction along 2 under stress along 1."""
    nu13: float
    nu23: float


@dataclass(frozen=True, slots=True)
class ElasticResult:
    """Voigt (upper) and Reuss (lower) bounds of the effective properties."""

    voigt: EffectiveElastic
    reuss: EffectiveElastic
    frame: np.ndarray = field(repr=False)
    """Rows: the frame axes 1, 2, 3 as unit vectors in array coordinates ``[z, y, x]``."""
    n_voxels: int
    """Voxels averaged."""


# --- tensors ---------------------------------------------------------------------------------


def _ply_compliance(m: Material) -> np.ndarray:
    """6x6 engineering compliance of the ply in its own axes (1 = fibre)."""
    p = m.ply
    E1, E2, nu12, nu23, G12 = p.E1, p.E2, p.nu12, p.nu23, m.shear_law.G12
    G23 = E2 / (2.0 * (1.0 + nu23))
    if abs(G23 / p.G23 - 1.0) > 1e-6:
        raise ValueError(
            f"{m.name}: G23 = {p.G23} is not E2 / (2 (1 + nu23)) = {G23}; the ply is not "
            "transversely isotropic"
        )
    S = np.zeros((6, 6))
    S[0, 0] = 1.0 / E1
    S[1, 1] = S[2, 2] = 1.0 / E2
    S[0, 1] = S[1, 0] = S[0, 2] = S[2, 0] = -nu12 / E1
    S[1, 2] = S[2, 1] = -nu23 / E2
    S[3, 3] = 1.0 / G23
    S[4, 4] = S[5, 5] = 1.0 / G12
    return S


def _to_tensor(M: np.ndarray, compliance: bool) -> np.ndarray:
    """Voigt 6x6 -> 4th-order tensor (compliance shear terms carry factors 2 and 4)."""
    T = np.zeros((3, 3, 3, 3))
    for p_, (i, j) in enumerate(_VOIGT):
        for q_, (k, m_) in enumerate(_VOIGT):
            f = 1.0
            if compliance:
                f = (0.5 if p_ > 2 else 1.0) * (0.5 if q_ > 2 else 1.0)
            for a, b in {(i, j), (j, i)}:
                for c, d in {(k, m_), (m_, k)}:
                    T[a, b, c, d] = f * M[p_, q_]
    return T


def _to_voigt(T: np.ndarray, compliance: bool) -> np.ndarray:
    M = np.empty((6, 6))
    for p_, (i, j) in enumerate(_VOIGT):
        for q_, (k, m_) in enumerate(_VOIGT):
            f = 1.0
            if compliance:
                f = (2.0 if p_ > 2 else 1.0) * (2.0 if q_ > 2 else 1.0)
            M[p_, q_] = f * T[i, j, k, m_]
    return M


def _invariants(T: np.ndarray) -> tuple[float, ...]:
    """B1..B5 of a tensor transversely isotropic about axis 1 (index 0)."""
    B5 = T[1, 2, 1, 2]
    B4 = T[1, 1, 2, 2]
    B2 = T[0, 0, 1, 1] - B4
    B3 = T[0, 1, 0, 1] - B5
    B1 = T[0, 0, 0, 0] - 2 * B2 - 4 * B3 - B4 - 2 * B5
    return B1, B2, B3, B4, B5


def _average(T: np.ndarray, a2: np.ndarray, a4: np.ndarray) -> np.ndarray:
    B1, B2, B3, B4, B5 = _invariants(T)
    d = np.eye(3)
    return (
        B1 * a4
        + B2 * (np.einsum("ij,kl->ijkl", a2, d) + np.einsum("ij,kl->ijkl", d, a2))
        + B3
        * (
            np.einsum("ik,jl->ijkl", a2, d)
            + np.einsum("il,jk->ijkl", a2, d)
            + np.einsum("jk,il->ijkl", a2, d)
            + np.einsum("jl,ik->ijkl", a2, d)
        )
        + B4 * np.einsum("ij,kl->ijkl", d, d)
        + B5 * (np.einsum("ik,jl->ijkl", d, d) + np.einsum("il,jk->ijkl", d, d))
    )


def _moments(v: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """<u_i u_j> and <u_i u_j u_k u_l> of u = R v / |v| for v (3, N), in float64 blocks."""
    a2 = np.zeros((3, 3))
    a4 = np.zeros((3, 3, 3, 3))
    n = v.shape[1]
    for s in range(0, n, _CHUNK):
        c = R @ v[:, s : s + _CHUNK].astype(np.float64)
        c /= np.linalg.norm(c, axis=0)
        a2 += np.einsum("in,jn->ij", c, c)
        a4 += np.einsum("in,jn,kn,ln->ijkl", c, c, c, c, optimize=True)
    return a2 / n, a4 / n


def _constants(C: np.ndarray, S: np.ndarray) -> EffectiveElastic:
    return EffectiveElastic(
        stiffness=C,
        compliance=S,
        E1=1.0 / S[0, 0],
        E2=1.0 / S[1, 1],
        E3=1.0 / S[2, 2],
        G23=1.0 / S[3, 3],
        G13=1.0 / S[4, 4],
        G12=1.0 / S[5, 5],
        nu12=-S[0, 1] / S[0, 0],
        nu13=-S[0, 2] / S[0, 0],
        nu23=-S[1, 2] / S[1, 1],
    )


def _frame(v: np.ndarray, frame: str) -> np.ndarray:
    if frame == "array":
        return np.eye(3)
    if frame != "mean":
        raise ValueError(f"frame must be 'mean' or 'array', got {frame!r}")
    e1 = mean_direction(v)
    ey = np.array([0.0, 1.0, 0.0])
    e2 = ey - (ey @ e1) * e1
    if np.linalg.norm(e2) < 1e-6:  # mean direction along y: use x instead
        ex = np.array([0.0, 0.0, 1.0])
        e2 = ex - (ex @ e1) * e1
    e2 /= np.linalg.norm(e2)
    return np.array([e1, e2, np.cross(e1, e2)])


# --- public ----------------------------------------------------------------------------------


def from_directions(
    m: Material, vector: np.ndarray, mask: np.ndarray | None = None, frame: str = "mean"
) -> ElasticResult:
    """Voigt and Reuss bounds of the effective elastic properties.

    Parameters
    ----------
    m
        Material of the ply.
    vector
        Fibre directions ``(3, ...)`` as :attr:`inspection.orientation.FiberDirection.vector`
        (components ``[z, y, x]``; the sign is irrelevant).
    mask
        Optional boolean array of ``vector.shape[1:]``: the voxels to average, e.g.
        ``anisotropy(d.eigenvalues) > 0.5`` to leave out voxels without a clear direction.
    frame
        ``"mean"`` (default) or ``"array"``; see the module description.

    Returns
    -------
    ElasticResult

    Raises
    ------
    ValueError
        If no voxel is selected, the frame is unknown, or the ply data are not
        transversely isotropic (``G23 != E2 / (2 (1 + nu23))``).
    """
    vector = np.asarray(vector)
    if vector.ndim < 2 or vector.shape[0] != 3:
        raise ValueError(f"vector must have shape (3, ...), got {vector.shape}")
    v = vector.reshape(3, -1)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != vector.shape[1:]:
            raise ValueError(f"mask shape {mask.shape} != {vector.shape[1:]}")
        v = v[:, mask.ravel()]
    if v.shape[1] == 0:
        raise ValueError("no voxels to average")

    R = _frame(v, frame)
    a2, a4 = _moments(v, R)

    S_ply = _ply_compliance(m)
    C_ply = np.linalg.inv(S_ply)
    C_v = _to_voigt(_average(_to_tensor(C_ply, False), a2, a4), False)
    S_r = _to_voigt(_average(_to_tensor(S_ply, True), a2, a4), True)
    voigt = _constants(C_v, np.linalg.inv(C_v))
    reuss = _constants(np.linalg.inv(S_r), S_r)
    return ElasticResult(voigt=voigt, reuss=reuss, frame=R, n_voxels=int(v.shape[1]))
