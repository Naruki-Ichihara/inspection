"""Wall time from the CT region to the fibre paths, for regions of three sizes
(``examples/bench_walltime.py``, its table ``examples/bench_walltime.csv``). (a) The
regions on one CT cross-section (as Fig. S1 of the Composites A paper): y along the page,
x down, one scale, S and M on the first line and L on the second, left-aligned, S marked in
M and L; (b) the fibre paths tracked in each region (``examples/bench_walltime_paths.npz``)
seen along x, y along the page and z down, the regions side by side to one scale, coloured
by their angle to the paths' mean direction; (c) the median time of each step, stacked,
per region; (d) the time of each step against the number of voxels, log-log (the colours
of (c)), with a line proportional to the volume.

    python fig_walltime.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from fig_example import ANGLE, ANGLE_CMAP, _info, _volume
from figstyle import MM, NPG, WIDTH, save
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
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
NAMES = ("S", "M", "L")  # the regions, by size
SLICE = 200  # (a): z of the cross-section
VOXEL = 0.496  # um
BAR = 50.0  # um: the scale bars
LABEL = 5.0  # mm above each image, for its name
PATH_LW = 0.3  # (b): pt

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


def ct_panel(fig, sizes, top, height) -> float:
    """(a) at ``top`` (mm from the figure's top); the mm it takes."""
    corners = regions(sizes)
    vol = _volume()
    lo, hi = _info()["window"]
    scale = WIDTH["double"] / sizes[-1]  # mm per voxel: L across the page
    row = X * scale
    lines = [((0, 1), LABEL), ((2,), LABEL + row + LABEL)]  # S and M, then L
    sy = corners[0][0]  # S, marked in M and L
    for members, y_top in lines:
        left = 0.0
        for k in members:
            (y0, x0), size = corners[k], sizes[k]
            w = size * scale
            ax = fig.add_axes([left / WIDTH["double"], 1 - (top + y_top + row) / height,
                               w / WIDTH["double"], row / height])  # fmt: skip
            img = np.asarray(vol[SLICE, y0 : y0 + size, x0 : x0 + X])
            ext = (y0, y0 + size, x0 + X, x0)
            ax.imshow(img.T, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest", extent=ext)
            if k:
                ax.add_patch(Rectangle((sy, x0), sizes[0], X, fill=False, ec="white", lw=1.0,
                                       ls=(0, (3, 2))))  # fmt: skip
            ax.set_xlim(y0, y0 + size)
            ax.set_ylim(x0 + X, x0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0, 1.06, NAMES[k], transform=ax.transAxes, ha="left", va="bottom")
            left += w + 4.0
    # the scale bar to the right of M
    x = (sizes[0] + sizes[1]) * scale + 8.0 + 4.0
    y = top + LABEL + row / 2
    _scale_bar(fig, x, y, scale, height)
    return 2 * (LABEL + row)


def _scale_bar(fig, x, y, scale, height) -> None:
    """A ``BAR`` um bar from ``x`` (mm) at ``y`` (mm from the top), its label under it."""
    length = BAR / VOXEL * scale
    fx = lambda v: v / WIDTH["double"]  # noqa: E731
    fy = lambda v: 1 - v / height  # noqa: E731
    fig.add_artist(plt.Line2D([fx(x), fx(x + length)], [fy(y)] * 2, color="black", lw=1.5,
                              solid_capstyle="butt"))  # fmt: skip
    fig.text(fx(x + length / 2), fy(y + 1.0), f"{BAR:g} \u00b5m", ha="center", va="top")


def paths(sizes):
    """Per region, the paths as (z, y, x) arrays, and the mean direction of all of them."""
    stored = np.load(PATHS)
    out = []
    for size in sizes:
        pts, off = stored[f"centres_{size}"], stored[f"offsets_{size}"]
        out.append([pts[a:b] for a, b in zip(off[:-1], off[1:], strict=True) if b - a > 1])
    tangents = [np.gradient(p, axis=0) for ps in out for p in ps]
    mean = np.vstack([t / np.linalg.norm(t, axis=1, keepdims=True) for t in tangents]).mean(0)
    return out, mean / np.linalg.norm(mean)


def paths_panel(fig, sizes, top, height) -> float:
    """(b) at ``top`` (mm from the figure's top), the angle's colour bar to its right; the
    mm it takes."""
    ps, mean = paths(sizes)
    gap = 4.0  # mm between the regions
    room = 32.0  # mm at the right for the colour bar
    scale = (WIDTH["double"] - room - 2 * gap) / sum(sizes)
    tall = Z * scale
    norm = plt.Normalize(*ANGLE)
    left = 0.0
    for k, size in enumerate(sizes):
        w = size * scale
        ax = fig.add_axes([left / WIDTH["double"], 1 - (top + LABEL + tall) / height,
                           w / WIDTH["double"], tall / height])  # fmt: skip
        segs, tilt = [], []
        for p in ps[k]:
            t = np.gradient(p, axis=0)
            t /= np.linalg.norm(t, axis=1, keepdims=True)
            a = np.degrees(np.arccos(np.clip(np.abs(t @ mean), 0, 1)))
            yz = p[:, [1, 0]]
            segs.append(np.stack([yz[:-1], yz[1:]], axis=1))
            tilt.append(0.5 * (a[:-1] + a[1:]))
        lc = LineCollection(np.concatenate(segs), cmap=ANGLE_CMAP, norm=norm, lw=PATH_LW,
                            capstyle="round")  # fmt: skip
        lc.set_array(np.concatenate(tilt))
        ax.add_collection(lc)
        ax.set_xlim(0, size)
        ax.set_ylim(Z, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0, 1.02, NAMES[k], transform=ax.transAxes, ha="left", va="bottom")
        left += w + gap
    cax = fig.add_axes([(left + 4.0) / WIDTH["double"], 1 - (top + LABEL + tall) / height,
                        2.0 / WIDTH["double"], 0.6 * tall / height])  # fmt: skip
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, ANGLE_CMAP), cax=cax)
    cb.set_label("Angle to the mean\ndirection (°)")
    cb.ax.tick_params(direction="in")
    _scale_bar(fig, left + 4.0, top + LABEL + 0.15 * tall, scale, height)
    return LABEL + tall


def main() -> None:
    sizes, t = table()
    voxels = X * sizes * Z
    fibres = t["fibres (count)"].astype(int)
    groups = [(label, sum(t[s] for s in steps), c) for label, steps, c in GROUPS]

    scale = WIDTH["double"] / sizes[-1]
    top_a = 6.0
    top_b = top_a + 2 * (LABEL + X * scale) + 7.0
    tall_b = Z * (WIDTH["double"] - 32.0 - 8.0) / sizes.sum()
    top_c = top_b + LABEL + tall_b + 9.0
    low = 58.0  # mm: (c) and (d) with their tick labels
    height = top_c + low
    fig = plt.figure(figsize=(WIDTH["double"] * MM, height * MM))
    ct_panel(fig, sizes, top_a, height)
    paths_panel(fig, sizes, top_b, height)
    for letter, y in zip("ab", (top_a, top_b), strict=True):
        fig.text(0, 1 - (y - 1.0) / height, f"({letter})", fontweight="bold", va="bottom")

    # (c) and (d) of one size, from the left; the right is left empty
    panel_w, gap, left = 62.0, 18.0, 14.0  # mm
    panel_h = low - 2.0 - 20.0
    a, b = (
        fig.add_axes((x / WIDTH["double"], 20.0 / height,
                      panel_w / WIDTH["double"], panel_h / height))  # fmt: skip
        for x in (left, left + panel_w + gap)
    )
    # (c) stacked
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
    a.legend(loc="upper left", fontsize=8, frameon=False)
    axes_style(a)

    # (d) log-log against the volume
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
    b.legend(loc="upper left", fontsize=8, frameon=False)  # the steps' colours as in (c)
    axes_style(b)
    # (c) at the left edge under (a) and (b); (d) as far left of its axes
    for x, letter in ((0.0, "c"), (panel_w + gap, "d")):
        fig.text(x / WIDTH["double"], 1 - (top_c - 1.0) / height, f"({letter})",
                 fontweight="bold", va="bottom")  # fmt: skip
    save(fig, "fig_walltime")


if __name__ == "__main__":
    main()
