"""Fibre orientation from the structure tensor.

The fibre direction at a voxel is the eigenvector of the structure tensor with the
SMALLEST eigenvalue: the direction along which the intensity varies least.
:func:`fiber_direction` solves every voxel once; the angle functions all work on its
result, so the eigen-analysis is never repeated.

Conventions
-----------
* Coordinates as an image stack, ``volume[z, y, x]``: ``x`` rightwards, ``y`` downwards,
  ``z`` the slice (the nominal fibre direction).
* Vectors are stored ``(3, z, y, x)`` with components in the same (array-axis) order,
  ``[v_z, v_y, v_x]`` (also available as :attr:`FiberDirection.z`, ``.y``, ``.x``),
  unit length, with the sign chosen so ``v_z >= 0``. A fibre direction has no sign:
  ``v`` and ``-v`` are the same fibre, and every angle here treats them as such.
* Angles are in degrees. The azimuth is measured from ``+x`` towards ``+y``; since ``y``
  points down, it runs clockwise on screen.

Examples
--------
>>> import numpy as np
>>> from inspection.structure_tensor import structure_tensor
>>> from inspection.orientation import fiber_direction, polar_azimuth
>>> vol = np.random.default_rng(0).random((16, 16, 16), dtype=np.float32)
>>> d = fiber_direction(structure_tensor(vol, sigma=2.0))
>>> theta, phi = polar_azimuth(d.vector)
>>> theta.shape
(16, 16, 16)
"""

from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np

__all__ = [
    "FiberDirection",
    "angle_to",
    "anisotropy",
    "fiber_direction",
    "mean_direction",
    "polar_azimuth",
    "projected_tilts",
]


@dataclass(frozen=True, slots=True)
class FiberDirection:
    """Result of :func:`fiber_direction`."""

    vector: np.ndarray
    """Fibre direction, ``float32 (3, z, y, x)``, components ``[v_z, v_y, v_x]``, unit
    length, ``v_z >= 0``."""
    eigenvalues: np.ndarray
    """Structure-tensor eigenvalues, ``float32 (3, z, y, x)``, ascending."""

    @property
    def z(self) -> np.ndarray:
        """``v_z``, the component along the slice axis (``vector[0]``)."""
        return self.vector[0]

    @property
    def y(self) -> np.ndarray:
        """``v_y``, the component along the rows, downwards (``vector[1]``)."""
        return self.vector[1]

    @property
    def x(self) -> np.ndarray:
        """``v_x``, the component along the columns, rightwards (``vector[2]``)."""
        return self.vector[2]


def fiber_direction(tensor: np.ndarray) -> FiberDirection:
    """Fibre direction and eigenvalues at every voxel.

    The symmetric 3x3 eigenproblem is solved in closed form (trigonometric solution of
    the characteristic cubic) in double precision; the eigenvector of the smallest
    eigenvalue is the largest cross product of two rows of ``S - lambda_min I``. Where the
    direction is undefined (an isotropic tensor, e.g. a uniform region) the vector is
    ``[1, 0, 0]`` (along ``z``); such voxels have :func:`anisotropy` 0.

    Parameters
    ----------
    tensor
        Structure tensor ``(6, z, y, x)``, as from
        :func:`inspection.structure_tensor.structure_tensor`.

    Returns
    -------
    FiberDirection
    """
    tensor = np.asarray(tensor)
    if tensor.ndim < 2 or tensor.shape[0] != 6:
        raise ValueError(f"tensor must have shape (6, ...), got {tensor.shape}")
    shape = tensor.shape[1:]
    flat = np.ascontiguousarray(tensor.reshape(6, -1))
    vec = np.empty((3, flat.shape[1]), dtype=np.float32)
    lam = np.empty((3, flat.shape[1]), dtype=np.float32)
    _eig_kernel(flat, vec, lam)
    return FiberDirection(vec.reshape(3, *shape), lam.reshape(3, *shape))


@numba.njit(parallel=True, cache=True)
def _eig_kernel(s, vec, lam):  # pragma: no cover
    third = 1.0 / 3.0
    for i in numba.prange(s.shape[1]):
        a = float(s[0, i])
        b = float(s[1, i])
        c = float(s[2, i])
        d = float(s[3, i])
        e = float(s[4, i])
        f = float(s[5, i])
        q = (a + d + f) * third
        p1 = b * b + c * c + e * e
        p2 = (a - q) ** 2 + (d - q) ** 2 + (f - q) ** 2 + 2.0 * p1
        if p2 <= 1e-30 * (q * q + 1e-300):  # isotropic: direction undefined
            lam[0, i] = q
            lam[1, i] = q
            lam[2, i] = q
            vec[0, i] = 1.0
            vec[1, i] = 0.0
            vec[2, i] = 0.0
            continue
        p = np.sqrt(p2 / 6.0)
        ba = (a - q) / p
        bd = (d - q) / p
        bf = (f - q) / p
        bb = b / p
        bc = c / p
        be = e / p
        r = 0.5 * (ba * (bd * bf - be * be) - bb * (bb * bf - be * bc) + bc * (bb * be - bd * bc))
        if r <= -1.0:
            phi = np.pi / 3.0
        elif r >= 1.0:
            phi = 0.0
        else:
            phi = np.arccos(r) / 3.0
        l_max = q + 2.0 * p * np.cos(phi)
        l_min = q + 2.0 * p * np.cos(phi + 2.0 * np.pi / 3.0)
        l_mid = 3.0 * q - l_max - l_min
        lam[0, i] = l_min
        lam[1, i] = l_mid
        lam[2, i] = l_max
        # rows of S - l_min I; the eigenvector is orthogonal to all three
        r0x, r0y, r0z = a - l_min, b, c
        r1x, r1y, r1z = b, d - l_min, e
        r2x, r2y, r2z = c, e, f - l_min
        c01x = r0y * r1z - r0z * r1y
        c01y = r0z * r1x - r0x * r1z
        c01z = r0x * r1y - r0y * r1x
        c02x = r0y * r2z - r0z * r2y
        c02y = r0z * r2x - r0x * r2z
        c02z = r0x * r2y - r0y * r2x
        c12x = r1y * r2z - r1z * r2y
        c12y = r1z * r2x - r1x * r2z
        c12z = r1x * r2y - r1y * r2x
        n01 = c01x * c01x + c01y * c01y + c01z * c01z
        n02 = c02x * c02x + c02y * c02y + c02z * c02z
        n12 = c12x * c12x + c12y * c12y + c12z * c12z
        if n01 >= n02 and n01 >= n12:
            vx, vy, vz, nn = c01x, c01y, c01z, n01
        elif n02 >= n12:
            vx, vy, vz, nn = c02x, c02y, c02z, n02
        else:
            vx, vy, vz, nn = c12x, c12y, c12z, n12
        if nn <= 0.0:
            vx, vy, vz, nn = 1.0, 0.0, 0.0, 1.0
        inv = 1.0 / np.sqrt(nn)
        if vx < 0.0:
            inv = -inv
        vec[0, i] = vx * inv
        vec[1, i] = vy * inv
        vec[2, i] = vz * inv


def anisotropy(eigenvalues: np.ndarray) -> np.ndarray:
    """Confidence of the direction, ``(lambda_max - lambda_min) / (lambda_max + lambda_min)``.

    0 where the tensor is isotropic (no preferred direction), towards 1 where one
    direction clearly dominates. Use it to mask voxels whose direction is not meaningful
    (matrix-rich regions, voids).

    Parameters
    ----------
    eigenvalues
        ``(3, ...)``, ascending, as :attr:`FiberDirection.eigenvalues`.

    Returns
    -------
    numpy.ndarray
        ``float32``, shape ``eigenvalues.shape[1:]``.
    """
    lo = eigenvalues[0].astype(np.float64)
    hi = eigenvalues[2].astype(np.float64)
    den = hi + lo
    out = np.zeros_like(den)
    np.divide(hi - lo, den, out=out, where=den > 0)
    return out.astype(np.float32)


def polar_azimuth(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Polar and azimuthal angle of the fibre direction.

    Parameters
    ----------
    vector
        ``(3, ...)`` as :attr:`FiberDirection.vector`.

    Returns
    -------
    theta, phi : numpy.ndarray
        ``theta`` in [0, 90]: angle from the ``z`` axis. ``phi`` in (-180, 180]: direction
        of the tilt in the ``x``-``y`` plane, ``atan2(v_y, v_x)``, from ``+x`` towards
        ``+y`` (clockwise on screen, ``y`` pointing down).
    """
    vz, vy, vx = (vector[k].astype(np.float64) for k in range(3))
    theta = np.degrees(np.arctan2(np.hypot(vx, vy), np.abs(vz)))
    phi = np.degrees(np.arctan2(vy, vx))
    return theta.astype(np.float32), phi.astype(np.float32)


def projected_tilts(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tilt of the fibre direction projected on the ``x``-``z`` and ``y``-``z`` planes.

    Parameters
    ----------
    vector
        ``(3, ...)`` as :attr:`FiberDirection.vector` (``v_z >= 0``).

    Returns
    -------
    tilt_x, tilt_y : numpy.ndarray
        In [-90, 90]: ``atan2(v_x, v_z)``, the tilt towards ``+x`` seen in the ``x``-``z``
        plane, and ``atan2(v_y, v_z)``, the tilt towards ``+y`` in the ``y``-``z`` plane.
    """
    vz, vy, vx = (vector[k].astype(np.float64) for k in range(3))
    vz = np.abs(vz)
    tx = np.degrees(np.arctan2(vx, vz))
    ty = np.degrees(np.arctan2(vy, vz))
    return tx.astype(np.float32), ty.astype(np.float32)


def angle_to(vector: np.ndarray, reference) -> np.ndarray:
    """Angle between the fibre direction and a reference direction.

    Parameters
    ----------
    vector
        ``(3, ...)`` as :attr:`FiberDirection.vector`.
    reference
        Direction ``[z, y, x]``; normalised here.

    Returns
    -------
    numpy.ndarray
        In [0, 90]; ``v`` and ``-v`` give the same angle.
    """
    ref = np.asarray(reference, dtype=np.float64)
    if ref.shape != (3,) or not np.any(ref):
        raise ValueError(f"reference must be a non-zero 3-vector, got {reference!r}")
    ref = ref / np.linalg.norm(ref)
    dot = sum(ref[k] * vector[k].astype(np.float64) for k in range(3))
    return np.degrees(np.arccos(np.clip(np.abs(dot), 0.0, 1.0))).astype(np.float32)


def mean_direction(vector: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Mean fibre direction: principal eigenvector of the orientation tensor <v v^T>.

    Unlike a plain mean of vectors, this does not depend on the sign of each ``v``.

    Parameters
    ----------
    vector
        ``(3, ...)`` as :attr:`FiberDirection.vector`.
    mask
        Optional boolean array of shape ``vector.shape[1:]``: voxels to include.

    Returns
    -------
    numpy.ndarray
        Unit vector ``[z, y, x]`` with ``z >= 0``.
    """
    v = vector.reshape(3, -1)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != vector.shape[1:]:
            raise ValueError(f"mask shape {mask.shape} != {vector.shape[1:]}")
        v = v[:, mask.ravel()]
    if v.shape[1] == 0:
        raise ValueError("no voxels to average")
    t = _orientation_tensor_sum(np.ascontiguousarray(v))
    w, e = np.linalg.eigh(t)
    m = e[:, np.argmax(w)]
    return m if m[0] >= 0 else -m


@numba.njit(parallel=True, cache=True)
def _orientation_tensor_sum(v):  # pragma: no cover
    n = v.shape[1]
    s = np.zeros(6)
    s00 = 0.0
    s01 = 0.0
    s02 = 0.0
    s11 = 0.0
    s12 = 0.0
    s22 = 0.0
    for i in numba.prange(n):
        x = float(v[0, i])
        y = float(v[1, i])
        z = float(v[2, i])
        s00 += x * x
        s01 += x * y
        s02 += x * z
        s11 += y * y
        s12 += y * z
        s22 += z * z
    s[0], s[1], s[2], s[3], s[4], s[5] = s00, s01, s02, s11, s12, s22
    t = np.empty((3, 3))
    t[0, 0], t[0, 1], t[0, 2] = s[0], s[1], s[2]
    t[1, 0], t[1, 1], t[1, 2] = s[1], s[3], s[4]
    t[2, 0], t[2, 1], t[2, 2] = s[2], s[4], s[5]
    return t / n
