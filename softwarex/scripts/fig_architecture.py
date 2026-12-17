"""Software architecture: the GUI and the Python API on the plugins and the core.

Three layers, drawn in mm on a 190 mm wide canvas: the GUI (the viewer) and the Python API
at the top, the optional plugins in the middle, the core at the bottom. Arrows point
from a layer to the one it imports; the core never imports the plugins. A band at the
bottom follows the data from the CT volume to the mesh and the strength.

    python fig_architecture.py      # figures/fig_architecture.pdf, .png
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from figstyle import MM, NPG, WIDTH, save

W, H = WIDTH["double"], 98.0  # mm
# neutral greys for the layers, one accent (npg blue) for the data
ACCENT = NPG[3]
FILL = {"gui": "#EDEDED", "plugin": "#F6F6F6", "core": "#E2E2E2", "data": "white"}
EDGE = {"gui": "#6E6E6E", "plugin": "#6E6E6E", "core": "#6E6E6E", "data": ACCENT}
STYLE = {"plugin": (0, (4, 2))}  # optional: dashed outline
LINE = 3.9  # mm between lines of text


def box(ax, x, y, w, h, kind, title=None, lines=(), size=8.5, lw=0.8):
    """A rounded box; the title and lines centred at its top."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5",
                                fc=FILL[kind], ec=EDGE[kind], lw=lw,
                                ls=STYLE.get(kind, "-")))
    if title:
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", weight="bold", size=10)
    for k, s in enumerate(lines):
        ax.text(x + w / 2, y + h - 6.8 - LINE * k, s, ha="center", va="top", size=size)


def module(ax, x, y, w, h, name, lines):
    """A white box: the module name, then what it does, centred."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1",
                                fc="white", ec="#9A9A9A", lw=0.6))
    ax.text(x + w / 2, y + h - 1.6, name, ha="center", va="top", family="monospace",
            weight="bold", size=9 if len(name) <= 20 else 8)
    for k, s in enumerate(lines):
        ax.text(x + w / 2, y + h - 6.0 - LINE * k, s, ha="center", va="top", size=8)


def arrow(ax, p, q, label=None, color="black", ls="-", side="right"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9,
                                 color=color, ls=ls, shrinkA=0, shrinkB=0))
    if label:
        ax.text((p[0] + q[0]) / 2 + 1.2, (p[1] + q[1]) / 2, label, ha="left",
                va="center", size=8, style="italic")


def main() -> None:
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_axis_off()

    # columns shared by the plugins and the core; a lane on the right for the direct import
    lane = 178.0
    mw = (lane - 4 * 3.0) / 3
    cols = [3.0 + k * (mw + 3.0) for k in range(3)]

    # --- top: GUI and API (y 83 ... 100) ---------------------------------------------
    box(ax, 0, 79, 136, 19, "gui", "GUI (PySide6, PyVista)", [
        "Viewer: 2D slices, 3D view, regions of interest, Results panel, scenes",
        "Tool windows: Orientation, Otsu, InSegt, UD fiber tracking, FE mesh, Composites",
        "Runs: settings and annotations kept with the results, reopened and applied again",
    ])
    box(ax, 140, 79, 50, 19, "gui", "Python API", [
        "Scripts and notebooks:",
        "the same functions",
        "as the GUI",
    ])

    # --- middle: plugins (y 56 ... 77) -----------------------------------------------------
    box(ax, 0, 52, lane, 21, "plugin", "Plugins (optional)")
    for x, name, lines in zip(cols, ("insegt", "ud_fiber_track", "composites"), (
        ["Interactive segmentation", "from a few annotated slices"],
        ["Fiber tracking and mending", "FE meshes, periodic (gmsh)"],
        ["Materials, shear law, elastic properties", "Compressive and bending strength"],
    )):
        module(ax, x, 54, mw, 13, name, lines)

    # --- bottom: core (y 29 ... 50) --------------------------------------------------------
    box(ax, 0, 25, lane, 21, "core", "Core (numba, NumPy, SciPy)")
    for x, name, lines in zip(cols, ("io · volume · roi", "structure_tensor · orientation",
                                     "segmentation"), (
        ["TIFF, DICOM; .vti export", "Axis transforms; regions of interest"],
        ["Structure tensor", "Fiber direction, angles, anisotropy"],
        ["Otsu threshold, watershed", "Cross-sections at probability peaks"],
    )):
        module(ax, x, 27, mw, 13, name, lines)

    # --- imports ---------------------------------------------------------------------------
    arrow(ax, (68, 79), (68, 73), "imports")
    arrow(ax, (160, 79), (160, 73), "imports")
    arrow(ax, (89, 52), (89, 46), "imports")
    ax.text(100, 49, "(the core never imports the plugins)", ha="left", va="center", size=8,
            style="italic")
    # the GUI and the API also use the core directly, past the plugins
    ax.plot([184, 184], [79, 35.5], color="black", lw=0.9, ls=(0, (3, 2)),
            solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch((184, 35.5), (lane, 35.5), arrowstyle="-|>",
                                 mutation_scale=9, lw=0.9, color="black", ls=(0, (3, 2)),
                                 shrinkA=0, shrinkB=0))
    ax.text(186.8, 57, "imports", ha="center", va="center", size=8, style="italic",
            rotation=-90)

    # --- data flow (y 0 ... 25) ------------------------------------------------------------
    ax.text(W / 2, 21.5, "Data", ha="center", va="center", weight="bold", size=10,
            color=ACCENT)
    bw, bh, gap = 34.0, 8.0, 5.0
    xs = [k * (bw + gap) for k in range(5)]

    def step(x, y, s):
        box(ax, x, y, bw, bh, "data", lw=0.9)
        ax.text(x + bw / 2, y + bh / 2, s, ha="center", va="center", size=8.5)

    up, mid, lo = 10.5, 5.25, 0.0
    step(xs[0], mid, "CT volume")
    step(xs[1], mid, "Orientation maps")
    step(xs[2], up, "Labels, cross-sections")
    step(xs[3], up, "Tracked fibers")
    step(xs[4], up, "FE mesh")
    step(xs[2], lo, "Compressive strength")
    c = ACCENT
    arrow(ax, (xs[1] - gap + 0.8, mid + bh / 2), (xs[1] - 0.8, mid + bh / 2), color=c)
    arrow(ax, (xs[2] - gap + 0.8, mid + bh / 2 + 1.5), (xs[2] - 0.8, up + bh / 2), color=c)
    arrow(ax, (xs[2] - gap + 0.8, mid + bh / 2 - 1.5), (xs[2] - 0.8, lo + bh / 2), color=c)
    for k in (3, 4):
        arrow(ax, (xs[k] - gap + 0.8, up + bh / 2), (xs[k] - 0.8, up + bh / 2), color=c)

    save(fig, "fig_architecture")


if __name__ == "__main__":
    main()
