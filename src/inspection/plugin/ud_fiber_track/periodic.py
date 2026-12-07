"""Periodic UD fibre morphologies: the fibres made to repeat across the sides of the region.

The region's sides are glued, ``x = 0`` to ``x = W`` and ``y = 0`` to ``y = H`` (a torus in
x and y; z, the fibre direction, is not periodic). A fibre crossing a side then continues
on the opposite one: it is the same fibre, translated by the period. For the arrangement
to be continuous across the seams:

1. **Field**: every fibre's lateral displacement ``u_f(z) = c_f(z) - p_f`` from its base
   position ``p_f`` (its centre in the middle slice) is spread over a grid (Gaussian
   weights of a diameter), twice: on the torus (periodic distances), and on the open
   region (plain distances).
2. **Helmholtz**: ``(1 - r^2 laplacian) U~ = U`` is solved in every slice, on the torus
   with periodic boundary conditions (by FFT; ``U~_t`` is continuous across the seams),
   and on the open region with zero normal derivative on the sides (``U~_o``). Far from
   the sides the two agree; near a side they differ by what the smooth motion must change
   to be continuous across the seam.
3. **Correction**: a fibre within ``band`` of a seam is moved by the difference
   ``U~_t(p_f, z) - U~_o(p_f, z)``, one farther by a cosine-ramped part of it, down to
   nothing beyond ``2 band``. Each fibre keeps its own deviation from the smooth motion
   (its tilt and waviness): only the smooth motion is made continuous, so the fibres by
   the sides are not straightened.
4. **Conflicts**: fibres closer than allowed across a seam (by the periodic distance) are
   resolved by the mesher (:func:`~.mesh.fibre_mesh` with ``periodic=True``): shifted
   apart or shrunk, and dropped if that fails.

Coordinates are those of :mod:`.tracking`: the stack ``(slice, row, column)``, slice ``k``
at ``k + 0.5``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["helmholtz_periodic", "periodic_lines", "seam_distance"]


def seam_distance(p: np.ndarray, width: float, height: float) -> np.ndarray:
    """Distance of points ``(..., 2)`` ``(row, column)`` to the nearest side of the region
    (where the torus is glued)."""
    r = np.mod(p[..., 0], height)
    c = np.mod(p[..., 1], width)
    return np.minimum.reduce([r, height - r, c, width - c])


def helmholtz_periodic(field: np.ndarray, length: float, spacing: tuple[float, float]):
    """Solve ``(1 - length^2 laplacian) u = field`` on a periodic grid ``(..., ny, nx)``
    (the last two axes; spacing ``(dy, dx)``), by FFT."""
    ny, nx = field.shape[-2:]
    ky = 2 * np.pi * np.fft.fftfreq(ny, spacing[0])
    kx = 2 * np.pi * np.fft.fftfreq(nx, spacing[1])
    k2 = ky[:, None] ** 2 + kx[None, :] ** 2
    return np.real(np.fft.ifft2(np.fft.fft2(field) / (1.0 + length**2 * k2)))


def _helmholtz_neumann(field: np.ndarray, length: float, spacing: tuple[float, float]):
    """``(1 - length^2 laplacian) u = field`` on a grid ``(..., ny, nx)`` of cell centres
    with zero normal derivative on its sides: the periodic solution of the field mirrored
    across them, cropped."""
    ny, nx = field.shape[-2:]
    mirrored = np.concatenate([field, field[..., ::-1, :]], axis=-2)
    mirrored = np.concatenate([mirrored, mirrored[..., ::-1]], axis=-1)
    return helmholtz_periodic(mirrored, length, spacing)[..., :ny, :nx]


def _clamped_bilinear(grid: np.ndarray, p: np.ndarray, spacing) -> np.ndarray:
    """Values of ``grid`` ``(Z, ny, nx, 2)`` at points ``p`` ``(F, 2)`` (row, column),
    clamped at the edges: ``(Z, F, 2)``."""
    ny, nx = grid.shape[1:3]
    y = np.clip(p[:, 0] / spacing[0] - 0.5, 0, ny - 1)
    x = np.clip(p[:, 1] / spacing[1] - 0.5, 0, nx - 1)
    i0 = np.minimum(np.floor(y).astype(int), ny - 2)
    j0 = np.minimum(np.floor(x).astype(int), nx - 2)
    ty, tx = (y - i0)[None, :, None], (x - j0)[None, :, None]
    return (
        grid[:, i0, j0] * (1 - ty) * (1 - tx)
        + grid[:, i0 + 1, j0] * ty * (1 - tx)
        + grid[:, i0, j0 + 1] * (1 - ty) * tx
        + grid[:, i0 + 1, j0 + 1] * ty * tx
    )


def _periodic_bilinear(grid: np.ndarray, p: np.ndarray, spacing) -> np.ndarray:
    """Values of ``grid`` ``(Z, ny, nx, 2)`` at points ``p`` ``(F, 2)`` (row, column),
    periodic: ``(Z, F, 2)``. Grid node ``(i, j)`` is at ``((i + 0.5) dy, (j + 0.5) dx)``."""
    ny, nx = grid.shape[1:3]
    y = p[:, 0] / spacing[0] - 0.5
    x = p[:, 1] / spacing[1] - 0.5
    i0, j0 = np.floor(y).astype(int), np.floor(x).astype(int)
    ty, tx = (y - i0)[None, :, None], (x - j0)[None, :, None]
    i0, j0 = np.mod(i0, ny), np.mod(j0, nx)
    i1, j1 = np.mod(i0 + 1, ny), np.mod(j0 + 1, nx)
    return (
        grid[:, i0, j0] * (1 - ty) * (1 - tx)
        + grid[:, i1, j0] * ty * (1 - tx)
        + grid[:, i0, j1] * (1 - ty) * tx
        + grid[:, i1, j1] * ty * tx
    )


def periodic_lines(
    lines: np.ndarray,
    z: np.ndarray,
    shape: tuple[int, int, int],
    diameter: float,
    length: float | None = None,
    band: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Make fibre trajectories continuous across the sides of the region.

    Parameters
    ----------
    lines
        ``(F, Z, 2)`` ``(row, column)`` of every fibre at the slice coordinates ``z``.
    z
        ``(Z,)`` slice coordinates; the middle one gives the base positions.
    shape
        ``(n, H, W)`` of the stack: the periods are ``W`` (columns) and ``H`` (rows).
    diameter
        Fibre diameter [voxels].
    length
        Helmholtz length ``r`` [voxels]; default a diameter.
    band
        Fibres within ``band`` of a side follow the periodic field fully, beyond
        ``2 band`` their own trajectory; default two diameters.

    Returns
    -------
    lines, info
        ``(F, Z, 2)`` periodic trajectories, and what was done.
    """
    d = float(diameter)
    length = d if length is None else float(length)
    band = 2.0 * d if band is None else float(band)
    _, h, w = shape
    j0 = int(np.argmin(np.abs(z - 0.5 * (z.min() + z.max()))))  # the middle
    base = lines[:, j0]  # (F, 2)
    disp = lines - base[:, None]  # (F, Z, 2)
    # the displacement field on a periodic grid of about half a diameter
    ny, nx = max(4, round(h / (0.5 * d))), max(4, round(w / (0.5 * d)))
    dy, dx = h / ny, w / nx
    gy, gx = (np.arange(ny) + 0.5) * dy, (np.arange(nx) + 0.5) * dx
    # periodic distances from every grid node to every base position
    pr, pc = np.mod(base[:, 0], h), np.mod(base[:, 1], w)
    ddy = np.abs(gy[:, None] - pr[None, :])
    ddy = np.minimum(ddy, h - ddy)  # (ny, F)
    ddx = np.abs(gx[:, None] - pc[None, :])
    ddx = np.minimum(ddx, w - ddx)  # (nx, F)
    sigma = d

    def spread(dy_, dx_):
        wy = np.exp(-(dy_**2) / (2 * sigma**2))
        wx = np.exp(-(dx_**2) / (2 * sigma**2))
        weight = wy[:, None, :] * wx[None, :, :]  # (ny, nx, F)
        norm = weight.sum(axis=2)
        norm = np.where(norm > 1e-12, norm, 1.0)
        return np.einsum("yxf,fzc->zyxc", weight, disp) / norm[None, :, :, None]

    # the smooth displacement field twice, alike but for the sides: on the torus (periodic
    # distances and boundary conditions), and on the open region (plain distances, the
    # Helmholtz equation with zero normal derivative on the sides)
    torus = spread(ddy, ddx)
    open_ = spread(np.abs(gy[:, None] - base[None, :, 0]), np.abs(gx[:, None] - base[None, :, 1]))
    smooth_t = np.stack(
        [helmholtz_periodic(torus[..., c], length, (dy, dx)) for c in range(2)], axis=-1
    )
    smooth_o = np.stack(
        [_helmholtz_neumann(open_[..., c], length, (dy, dx)) for c in range(2)], axis=-1
    )
    at_t = _periodic_bilinear(smooth_t, np.column_stack([pr, pc]), (dy, dx))  # (Z, F, 2)
    inside = np.column_stack([np.clip(base[:, 0], 0, h), np.clip(base[:, 1], 0, w)])
    at_o = _clamped_bilinear(smooth_o, inside, (dy, dx))
    # the correction that makes the smooth motion continuous across the seams; each
    # fibre keeps its own deviation from it (its tilt and waviness)
    correction = np.transpose(at_t - at_o, (1, 0, 2))  # (F, Z, 2)
    s = seam_distance(base, w, h)
    blend = np.clip((2 * band - s) / band, 0.0, 1.0)
    blend = 0.5 - 0.5 * np.cos(np.pi * blend)  # 1 within band, 0 beyond 2 band
    out = lines + blend[:, None, None] * correction
    moved = np.hypot(*(out - lines).transpose(2, 0, 1)).max(axis=1)
    info = {
        "periodic_length": length,
        "periodic_band": band,
        "periodic_fibres_blended": int((blend > 0).sum()),
        "periodic_largest_change": float(moved.max()) if len(moved) else 0.0,
    }
    return out, info
