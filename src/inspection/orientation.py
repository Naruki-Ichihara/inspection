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

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import numba
import numpy as np

__all__ = [
    "OUTPUTS",
    "FiberDirection",
    "OrientationMaps",
    "analyze",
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


# --- region analysis, bounded memory -----------------------------------------------------

OUTPUTS = ("theta", "phi", "tilt_x", "tilt_y", "angle", "anisotropy")
"""Maps :func:`analyze` can produce: :func:`polar_azimuth` (``theta``, ``phi``),
:func:`projected_tilts` (``tilt_x``, ``tilt_y``), :func:`angle_to` the reference
(``angle``) and :func:`anisotropy`."""

_EIGEN_LOCK = threading.Lock()
_BYTES_PER_VOXEL = 100  # sizes the blocks: a block with its halo is budget / this voxels
_WORK_PER_VOXEL = 32  # working memory per voxel of a block being computed (halo included)


def _block_sizes(shape, halo: int, chunk_size: int | None, budget: float) -> tuple[int, ...]:
    """Block edge per axis so a block with its halo works within ``budget`` bytes.

    With ``chunk_size``: slabs of that many slices, whole along ``y`` and ``x``.
    Otherwise cubes, as large as the budget allows (at least 16 voxels inside the halo),
    never larger than the region.
    """
    if chunk_size is not None:
        return (max(1, int(chunk_size)), shape[1], shape[2])
    edge = int((budget / _BYTES_PER_VOXEL) ** (1.0 / 3.0)) - 2 * halo
    edge = max(16, edge)
    return tuple(min(edge, n) for n in shape)


def analysis_memory(
    shape: tuple[int, int, int],
    sigma: float,
    n_maps: int,
    chunk_size: int | None = None,
    budget: float = 1e9,
    workers: int = 1,
) -> tuple[float, float, int]:
    """Memory of :func:`analyze` on a region of bounding box ``shape``, in bytes:
    ``(maps, block, concurrent)``, the float32 maps kept, the working memory of one block
    (the largest, its halo included) and the blocks computed at the same time. The peak is
    about ``maps + concurrent * block``."""
    from inspection.structure_tensor import _halo

    halo = _halo(sigma)
    sizes = _block_sizes(shape, halo, chunk_size, budget)
    n_blocks = int(np.prod([-(-n // s) for n, s in zip(shape, sizes, strict=True)]))
    block = float(np.prod([s + 2 * halo for s in sizes])) * _WORK_PER_VOXEL
    maps = float(np.prod(shape)) * 4 * n_maps
    return maps, block, max(1, min(int(workers), n_blocks))


@dataclass(frozen=True)
class OrientationMaps:
    """Result of :func:`analyze`: maps over a region's bounding box."""

    bounds: tuple[slice, slice, slice]
    """The bounding box within the volume, ``(z, y, x)`` slices."""
    maps: dict[str, np.ndarray]
    """``float32`` maps of the bounding box's shape; NaN outside the region."""
    mask: np.ndarray
    """Boolean mask of the region over the bounding box."""
    mean_direction: np.ndarray
    """Mean fibre direction of the region, ``[z, y, x]`` (see :func:`mean_direction`)."""
    reference: np.ndarray | None
    """Reference direction of the ``angle`` map, ``[z, y, x]``, if it was computed."""
    sigma: float
    """Integration scale used, in voxels."""

    def statistics(self) -> dict[str, dict[str, float]]:
        """Per map: ``count``, ``mean``, ``std``, ``p5``, ``p50``, ``p95`` over the region.

        ``phi`` is an angle on a circle: its mean and spread are only meaningful when the
        azimuths do not straddle the +180/-180 degree cut.
        """
        out = {}
        for name, values in self.maps.items():
            v = values[np.isfinite(values)].astype(np.float64)
            if v.size == 0:
                out[name] = dict.fromkeys(("mean", "std", "p5", "p50", "p95"), np.nan)
                out[name]["count"] = 0
                continue
            p5, p50, p95 = np.percentile(v, [5, 50, 95])
            out[name] = {
                "count": int(v.size),
                "mean": float(v.mean()),
                "std": float(v.std()),
                "p5": float(p5),
                "p50": float(p50),
                "p95": float(p95),
            }
        return out


def analyze(
    volume: np.ndarray,
    sigma: float,
    roi=None,
    outputs=("theta", "phi"),
    reference="mean",
    mode: str = "nearest",
    chunk_size: int | None = None,
    memory_budget: float = 1e9,
    workers: int = 1,
    progress=None,
) -> OrientationMaps:
    """Orientation maps of a region, computed slab by slab.

    The region's bounding box is cut into blocks, each padded on every side by the reach
    of the filters (taken from the volume beyond the region where it exists), so the maps
    equal those of the whole volume cropped to the region. Blocks are cubes sized to the
    memory budget (or, with ``chunk_size``, slabs along ``z``); blocks outside the region
    are skipped. Only the requested maps are kept: 4 bytes per voxel each.

    Parameters
    ----------
    volume
        Grayscale volume ``(z, y, x)``.
    sigma
        Integration scale in voxels, as in
        :func:`inspection.structure_tensor.structure_tensor`.
    roi
        A region of :mod:`inspection.roi`; ``None`` for the whole volume.
    outputs
        Names from :data:`OUTPUTS`.
    reference
        For the ``angle`` map: ``"mean"`` (the region's mean direction) or a direction
        ``[z, y, x]``.
    mode
        Boundary handling at the volume faces.
    chunk_size
        ``None``: cubic blocks sized to ``memory_budget``. A number: slabs of that many
        slices along ``z``, whole along ``y`` and ``x``.
    memory_budget
        Working memory of one block, in bytes, halo included, when ``chunk_size`` is
        ``None``.
    workers
        Blocks computed at the same time (threads). The working memory is ``workers``
        blocks; the result does not depend on it.
    progress
        Called as ``progress(done, total)`` after each block; an exception raised in it
        stops the computation and propagates.

    Returns
    -------
    OrientationMaps

    Raises
    ------
    ValueError
        If an output name or the reference is invalid, or the region holds no voxel.
    """
    from inspection.structure_tensor import _halo, structure_tensor

    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError(f"volume must be 3D (z, y, x), got shape {volume.shape}")
    outputs = tuple(dict.fromkeys(outputs))
    unknown = set(outputs) - set(OUTPUTS)
    if unknown:
        raise ValueError(f"unknown outputs {sorted(unknown)}; choose from {OUTPUTS}")
    if isinstance(reference, str) and reference != "mean":
        raise ValueError(f"reference must be 'mean' or a direction, got {reference!r}")
    if roi is None:
        bounds = tuple(slice(0, n) for n in volume.shape)
        mask = np.broadcast_to(np.ones((1, 1, 1), bool), volume.shape)
    else:
        bounds = roi.bounds(volume.shape)
        mask = roi.mask(volume.shape)
    shape = tuple(b.stop - b.start for b in bounds)
    if min(shape) == 0 or not mask.any():
        raise ValueError("the region holds no voxel")

    halo = _halo(sigma)
    sizes = _block_sizes(shape, halo, chunk_size, memory_budget)

    # the angle to the mean needs the mean first: keep theta and phi to rebuild vectors
    angle_to_mean = "angle" in outputs and isinstance(reference, str)
    kept = set(outputs)
    if angle_to_mean:
        kept = (kept - {"angle"}) | {"theta", "phi"}
    ref = None
    if "angle" in outputs and not angle_to_mean:
        ref = np.asarray(reference, dtype=float)
    maps = {name: np.full(shape, np.nan, dtype=np.float32) for name in kept}
    tensor_sum = np.zeros((3, 3))

    origin = tuple(b.start for b in bounds)
    blocks = [
        (z, y, x)
        for z in range(0, shape[0], sizes[0])
        for y in range(0, shape[1], sizes[1])
        for x in range(0, shape[2], sizes[2])
    ]
    stop = threading.Event()

    def block(corner: tuple[int, int, int]) -> np.ndarray:
        """Fill the maps for one block; returns its sum of v v^T over the region."""
        if stop.is_set():
            return np.zeros((3, 3))
        inner = [slice(c, min(c + s, n)) for c, s, n in zip(corner, sizes, shape, strict=True)]
        if not mask[tuple(inner)].any():  # outside the region: nothing to compute
            return np.zeros((3, 3))
        read, crop = [], [slice(None)]
        for a, sl in enumerate(inner):
            lo, hi = origin[a] + sl.start, origin[a] + sl.stop
            rlo, rhi = max(lo - halo, 0), min(hi + halo, volume.shape[a])
            read.append(slice(rlo, rhi))
            crop.append(slice(lo - rlo, hi - rlo))
        tensor = structure_tensor(volume[tuple(read)], sigma, mode=mode)
        with _EIGEN_LOCK:  # numba's parallel kernel: one caller at a time
            d = fiber_direction(np.ascontiguousarray(tensor[tuple(crop)]))
        del tensor
        m = np.asarray(mask[tuple(inner)])
        values = {}
        if {"theta", "phi"} & kept:
            values["theta"], values["phi"] = polar_azimuth(d.vector)
        if {"tilt_x", "tilt_y"} & kept:
            values["tilt_x"], values["tilt_y"] = projected_tilts(d.vector)
        if "anisotropy" in kept:
            values["anisotropy"] = anisotropy(d.eigenvalues)
        if "angle" in kept:
            values["angle"] = angle_to(d.vector, ref)
        for name in kept:
            maps[name][tuple(inner)] = np.where(m, values[name], np.nan)
        v = d.vector[:, m].astype(np.float64)
        return v @ v.T

    total = len(blocks)
    if workers <= 1:
        for done, corner in enumerate(blocks, start=1):
            tensor_sum += block(corner)
            if progress is not None:
                progress(done, total)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(block, corner) for corner in blocks]
            try:
                for done, future in enumerate(as_completed(futures), start=1):
                    tensor_sum += future.result()
                    if progress is not None:
                        progress(done, total)
            except BaseException:
                stop.set()  # blocks not started yet return at once
                for f in futures:
                    f.cancel()
                raise

    w, e = np.linalg.eigh(tensor_sum)
    mean = e[:, np.argmax(w)]
    mean = mean if mean[0] >= 0 else -mean
    if angle_to_mean:
        ref = mean
        theta, phi = np.radians(maps["theta"]), np.radians(maps["phi"])
        s = np.sin(theta)
        dot = ref[0] * np.cos(theta) + ref[1] * s * np.sin(phi) + ref[2] * s * np.cos(phi)
        maps["angle"] = np.degrees(np.arccos(np.clip(np.abs(dot), 0.0, 1.0))).astype(np.float32)
    elif ref is not None:
        ref = ref / np.linalg.norm(ref)
    maps = {name: maps[name] for name in outputs}
    return OrientationMaps(bounds, maps, mask, mean, ref, float(sigma))
