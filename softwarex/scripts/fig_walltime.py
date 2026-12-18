"""Wall time from the CT region to the fibre paths, for regions of three sizes
(``examples/bench_walltime.py``, its table ``examples/bench_walltime.csv``). (a) The
CT block around the regions in 3D (as Fig. 3f), the regions outlined; (b) the fibre
paths tracked in each region (``examples/bench_walltime_paths.npz``) in 3D, coloured by
their angle to
the paths' mean direction (as Fig. 3f), the regions side by side along z in one scene to
one scale (parallel projection, the view of Fig. 3f); (c) the median time of each step,
stacked, per region; (d) the time of each step against the number of voxels, log-log (the
colours of (c)), with a line proportional to the volume.

    python fig_walltime.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from fig_example import ANGLE, ANGLE_CMAP, OUTLINE, UP, VIEW, _info, _volume
from figstyle import MM, NPG, WIDTH, save
from matplotlib.ticker import NullFormatter

TABLE = Path(__file__).resolve().parents[2] / "examples" / "bench_walltime.csv"
PATHS = TABLE.with_name("bench_walltime_paths.npz")
REGION = "Box 1"  # the regions are widened along y from this one, as in the benchmark
X, Z = 80, 400  # voxels of the regions across (x) and along the fibres (z)
GROUPS = (  # label, the table's steps summed, colour
    ("Orientation", ("orientation",), NPG[0]),
    ("InSegt", ("InSegt training", "InSegt annotations", "InSegt probability"), NPG[1]),
    ("Cross-sections", ("cross-sections",), NPG[2]),
    ("Tracking and mending", ("paths (total)",), NPG[3]),
)
HEIGHT = 120.0  # mm
NAMES = ("S", "M", "L")  # the regions, by size
CT_PAD = (40, 130)  # (a): voxels shown beyond the regions at the high x and along y (the
# block starts at the regions' low x, so their outlines lie on the face seen)
GAP = 80.0  # (b): voxels between the regions along z
RESOLUTION = (9600, 4000)  # (b): rendered well above 600 dpi at the printed size
DPI = 1200  # the rendering of (b) is kept at its detail
TUBE = 1.6  # (b): voxels, the paths' tube radius


def table():
    """``(sizes, {step: times})`` of the medians (the JIT run left out)."""
    with TABLE.open() as f:
        rows = list(csv.reader(f))
    head = rows[0]
    cols = [i for i, h in enumerate(head) if h.startswith("median")]
    sizes = np.array([int(head[i].split("=")[1]) for i in cols])
    return sizes, {r[0]: np.array([float(r[i]) for i in cols]) for r in rows[1:]}


def axes_style(ax):
    ax.tick_params(direction="in", which="both", top=True, right=True)


def regions(sizes):
    """``(y0, x0)`` of each region in the volume: the benchmark's widening of ``REGION``."""
    roi = next(r for r in _info()["rois"] if r["name"] == REGION)
    centre = (roi["y"][0] + roi["y"][1]) // 2
    return [(centre - size // 2, roi["x"][0]) for size in sizes]


def _camera(pl, bounds=None):
    """The view of Fig. 3f, parallel projection, on everything drawn (or ``bounds``)."""
    b = np.array(pl.bounds if bounds is None else bounds).reshape(3, 2)
    centre = b.mean(1)
    pl.enable_parallel_projection()
    pl.camera.focal_point = centre
    pl.camera.position = centre + 1e4 * np.asarray(VIEW) / np.linalg.norm(VIEW)
    pl.camera.up = UP
    pl.reset_camera()
    pl.render()


def _shot(pl, points):
    """The render cut to what is drawn, and ``points`` (world) as (column, row) in it."""
    shown = []
    for pt in points:
        pl.renderer.SetWorldPoint(*pt, 1.0)
        pl.renderer.WorldToDisplay()
        x, y, _ = pl.renderer.GetDisplayPoint()
        shown.append((x, RESOLUTION[1] - y))
    img = pl.screenshot(transparent_background=True, return_img=True)
    pl.close()
    rows, cols = np.where(img[..., 3] > 0)
    r0, c0 = rows.min(), cols.min()
    img = img[r0 : rows.max() + 1, c0 : cols.max() + 1]
    return img, [(x - c0, y - r0) for x, y in shown]


def _face(img2d, origin, u, v):
    """A rectangle at ``origin`` spanned by unit vectors ``u`` (columns) and ``v`` (rows),
    coloured by ``img2d``."""
    import pyvista as pv

    nv, nu = img2d.shape
    A, B = np.meshgrid(np.arange(nu, dtype=float), np.arange(nv, dtype=float))
    pts = np.asarray(origin) + A[..., None] * np.asarray(u) + B[..., None] * np.asarray(v)
    g = pv.StructuredGrid(pts[..., 0], pts[..., 1], pts[..., 2])
    g.point_data["grey"] = np.asarray(img2d, np.float32).ravel(order="F")
    return g


def render_ct(sizes):
    """The CT block around the regions, its three faces turned to the camera with their
    grey values, the regions outlined; the image and where each label goes."""
    import pyvista as pv

    corners = regions(sizes)
    y0 = min(y for y, _ in corners) - CT_PAD[1]
    y1 = max(y + s for (y, _), s in zip(corners, sizes, strict=True)) + CT_PAD[1]
    x0, x1 = corners[0][1], corners[0][1] + X + CT_PAD[0]
    z0, z1 = 0, Z
    vol = _volume()
    lo, hi = _info()["window"]
    # the faces seen from VIEW: low x, low y, high z
    faces = [
        _face(np.asarray(vol[z1 - 1, y0:y1, x0:x1]), (x0, y0, z1 - 1), (1, 0, 0), (0, 1, 0)),
        _face(np.asarray(vol[z0:z1, y0, x0:x1]), (x0, y0, z0), (1, 0, 0), (0, 0, 1)),
        _face(np.asarray(vol[z0:z1, y0:y1, x0]), (x0, y0, z0), (0, 1, 0), (0, 0, 1)),
    ]
    pl = pv.Plotter(off_screen=True, window_size=RESOLUTION)
    pl.set_background("white")
    for f in faces:
        pl.add_mesh(f, scalars="grey", cmap="gray", clim=(lo, hi), lighting=False,
                    show_scalar_bar=False)  # fmt: skip
    labels = []
    for (y, x), size in zip(corners, sizes, strict=True):
        box = pv.Box((x - 0.5, x + X - 0.5, y - 0.5, y + size - 0.5, z0 - 0.5, z1 - 0.5))
        pl.add_mesh(box.extract_feature_edges(boundary_edges=False, manifold_edges=False),
                    color=NPG[0], line_width=18, lighting=False)  # fmt: skip
        labels.append((x, y, z1))  # the region's corner on the face at the high z
    _camera(pl, (x0, x1, y0, y1, z0, z1))
    return _shot(pl, labels)


def ct_panel(ax, img, labels) -> None:
    """The CT block in 3D with the regions outlined and named."""
    ax.imshow(img, interpolation="lanczos")
    for (x, y), name in zip(labels, NAMES, strict=True):
        ax.annotate(name, (x, y), xytext=(0, 6), textcoords="offset points", ha="center",
                    va="bottom", color=NPG[0], fontweight="bold")  # fmt: skip
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], -0.08 * img.shape[0])
    ax.axis("off")


def render_paths(sizes):
    """The paths of the regions as tubes coloured by their angle to the mean direction of
    all the paths (deg, on ``ANGLE``), side by side along z in one scene (one camera,
    parallel projection: one scale), with the outlines of the regions; the image cut to
    what is drawn, and where the label of each region goes in it (column, row)."""
    import pyvista as pv

    stored = np.load(PATHS)
    paths = []  # per region, (x, y, z) of each path, z shifted along
    for k, size in enumerate(sizes):
        pts, off = stored[f"centres_{size}"], stored[f"offsets_{size}"]
        shift = k * (Z + GAP)
        paths.append([np.column_stack([pts[a:b, 2], pts[a:b, 1], pts[a:b, 0] + shift])
                      for a, b in zip(off[:-1], off[1:], strict=True)])  # fmt: skip
    tangents = [[np.gradient(p, axis=0) for p in ps if len(p) > 1] for ps in paths]
    tangents = [[t / np.linalg.norm(t, axis=1, keepdims=True) for t in ts] for ts in tangents]
    mean = np.vstack([t for ts in tangents for t in ts]).mean(0)
    mean /= np.linalg.norm(mean)

    pl = pv.Plotter(off_screen=True, window_size=RESOLUTION)
    pl.set_background("white")
    boxes = []
    for k, (size, ps) in enumerate(zip(sizes, paths, strict=True)):
        for p in ps:
            if len(p) < 2:
                continue
            line = pv.Spline(p, len(p))
            t = np.gradient(np.asarray(line.points), axis=0)
            t /= np.linalg.norm(t, axis=1, keepdims=True)
            line.point_data["tilt"] = np.degrees(np.arccos(np.clip(np.abs(t @ mean), 0, 1)))
            pl.add_mesh(line.tube(radius=TUBE, n_sides=8), scalars="tilt", cmap=ANGLE_CMAP,
                        clim=ANGLE, show_scalar_bar=False, ambient=0.3)  # fmt: skip
        box = (0, X, 0, size, k * (Z + GAP), k * (Z + GAP) + Z)
        pl.add_mesh(pv.Box(box).outline(), color=OUTLINE, line_width=6)
        boxes.append(box)
    _camera(pl)
    points = [(a, b, c) for box in boxes for a in box[:2] for b in box[2:4] for c in box[4:]]
    img, shown = _shot(pl, points)
    shown = np.array(shown).reshape(len(boxes), 8, 2)
    # under the lowest corner of each box, at its middle across
    return img, [(c[:, 0].mean(), c[:, 1].max()) for c in shown]


def paths_panel(ax, cax, img, labels) -> None:
    """The rendered paths, each region labelled, and the colour bar of their angle."""
    ax.imshow(img, interpolation="lanczos")
    for (x, y), name in zip(labels, NAMES, strict=True):
        ax.text(x, y + 0.02 * img.shape[0], name, ha="center", va="top")
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0] * 1.1, 0)
    ax.axis("off")
    bar = plt.cm.ScalarMappable(plt.Normalize(*ANGLE), ANGLE_CMAP)
    cb = ax.figure.colorbar(bar, cax=cax, orientation="horizontal")
    cb.set_label("Angle to the mean direction (°)", fontsize=8)
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(labelsize=8, direction="in")


def main() -> None:
    sizes, t = table()
    voxels = X * sizes * Z
    fibres = t["fibres (count)"].astype(int)
    groups = [(label, sum(t[s] for s in steps), c) for label, steps, c in GROUPS]
    renders = [render_ct(sizes), render_paths(sizes)]  # (a), (b): their shapes set the row

    fig = plt.figure(figsize=(WIDTH["double"] * MM, HEIGHT * MM), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.72])
    top = grid[0, :].subgridspec(1, 2, width_ratios=[i.shape[1] / i.shape[0] for i, _ in renders])
    cx, dx = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    low = grid[1, :].subgridspec(1, 3, width_ratios=[1.0, 0.42, 1.0])
    a, key, b = (fig.add_subplot(low[i]) for i in range(3))
    key.axis("off")
    cax = dx.inset_axes([0.02, 0.9, 0.4, 0.045])
    # (a) stacked
    pos = np.arange(len(sizes))
    bottom = np.zeros(len(sizes))
    for label, v, c in groups:
        a.bar(pos, v, 0.6, bottom=bottom, color=c, label=label, edgecolor="black", lw=0.5)
        bottom += v
    for p, total in zip(pos, bottom, strict=True):
        a.text(p, total + 0.8, f"{total:.0f} s", ha="center", va="bottom", fontsize=8)
    ticks = zip(NAMES, sizes, fibres, strict=True)
    a.set_xticks(pos, [f"{m}\n{X}×{s}×{Z}\n{n} fibers" for m, s, n in ticks], fontsize=8)
    a.set_xlim(-0.6, len(sizes) - 0.4)
    a.set_ylim(0, bottom.max() * 1.2)
    a.set_xlabel("Region (voxels)")
    a.set_ylabel("Wall time (s)")
    axes_style(a)

    # (b) log-log against the volume
    for _, v, c in groups:  # the colours of (c)
        b.plot(voxels, v, "o-", color=c, ms=4, lw=1.0)
    b.plot(voxels, t["total"], "s-", color="black", ms=4, lw=1.0, label="Total")
    ref = t["total"][0] * voxels / voxels[0]
    b.plot(voxels, ref, "--", color="grey", lw=0.8, label=r"$\propto$ volume")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xticks(voxels, [f"{v / 1e6:.1f}" for v in voxels])
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_xlim(voxels[0] / 1.4, voxels[-1] * 1.4)
    b.set_ylim(0.05, 200)
    b.set_xlabel("Voxels in the region (millions)")
    b.set_ylabel("Wall time (s)")
    b.yaxis.set_minor_formatter(NullFormatter())
    handles = a.get_legend_handles_labels()[0] + b.get_legend_handles_labels()[0]
    key.legend(handles=handles, loc="center", fontsize=8, frameon=False)  # shared by (c), (d)
    axes_style(b)

    ct_panel(cx, *renders[0])
    paths_panel(dx, cax, *renders[1])

    for ax, letter in zip((cx, dx, a, b), "abcd", strict=True):
        ax.set_title(f"({letter})", loc="left", fontweight="bold")
    save(fig, "fig_walltime", dpi=DPI)


if __name__ == "__main__":
    main()
