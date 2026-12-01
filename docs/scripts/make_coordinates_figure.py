"""Draw docs/static/img/coordinates.svg, the axes of a volume, for the documentation.

    python scripts/make_coordinates_figure.py

The volume in oblique (cavalier) projection: x to the right, y downwards -- as in every
slice image -- and z, the slice index, receding up and to the right. Drawn with the figure
conventions of the papers (``figstyle.py`` of the paper sources): Arial text with STIX
maths, white background. A geometric sketch carries no loading case, so it uses black and
grey only; the palette's hues keep their meanings (blue compression, red bending, grey
experiment).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "static" / "img" / "coordinates.svg"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "mathtext.default": "it",
        "font.size": 17,
        "svg.fonttype": "path",  # glyphs as paths: renders the same without the fonts
    }
)
INK = "#000000"
GREY = "#808080"
FILL = "#C8C8C8"

DEPTH = 0.5 * np.array([np.cos(np.deg2rad(35.0)), np.sin(np.deg2rad(35.0))])


def P(x, y, z):
    """Volume (x right, y down, z into the page) -> page (right, up), cavalier projection."""
    return np.array([x, -y], float) + z * DEPTH


def arrow(ax, p, q, lw=1.4, ms=14, color=INK):
    ax.add_patch(
        FancyArrowPatch(
            tuple(p),
            tuple(q),
            arrowstyle="-|>",
            mutation_scale=ms,
            color=color,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
        )
    )


def line(ax, pts, **kw):
    ax.plot(*np.array([P(*q) for q in pts]).T, **kw)


def main():
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.set_aspect("equal")
    ax.axis("off")

    X, Y, Z = 5.0, 3.6, 6.0
    # the volume: front slice shaded, visible edges solid, hidden ones dashed
    ax.add_patch(
        Polygon(
            [P(0, 0, 0), P(X, 0, 0), P(X, Y, 0), P(0, Y, 0)],
            closed=True,
            fc=FILL,
            alpha=0.45,
            ec="none",
        )
    )
    solid = dict(color=GREY, lw=0.9)
    hidden = dict(color=GREY, lw=0.8, ls=(0, (3, 3)))
    for a, b in [
        ((0, 0, 0), (X, 0, 0)),
        ((X, 0, 0), (X, Y, 0)),
        ((X, Y, 0), (0, Y, 0)),
        ((0, Y, 0), (0, 0, 0)),
        ((0, 0, 0), (0, 0, Z)),
        ((X, 0, 0), (X, 0, Z)),
        ((X, Y, 0), (X, Y, Z)),
        ((0, 0, Z), (X, 0, Z)),
        ((X, 0, Z), (X, Y, Z)),
    ]:
        line(ax, [a, b], **solid)
    for a, b in [((0, Y, 0), (0, Y, Z)), ((0, Y, Z), (X, Y, Z)), ((0, 0, Z), (0, Y, Z))]:
        line(ax, [a, b], **hidden)

    # axes from the origin: the top-left corner of the first slice
    o = P(0, 0, 0)
    for q, lab, off, note, noff, rot in (
        (P(X + 1.3, 0, 0), "$x$", (0.3, 0.0), "column", (0.0, 0.25), 0),
        (P(0, Y + 1.2, 0), "$y$", (0.0, -0.35), "row", (-0.3, 0.0), 90),
        (P(0, 0, Z + 2.2), "$z$", (0.2, 0.2), "slice", (-0.35, 0.25), 35),
    ):
        arrow(ax, o, q)
        ax.text(*(q + np.array(off)), lab, fontsize=20, ha="center", va="center")
        mid = 0.5 * (o + q) + np.array(noff)
        ax.text(*mid, note, fontsize=13, color=INK, ha="center", va="center", rotation=rot)
    ax.plot(*o, "o", ms=5, color=INK)
    ax.text(
        *(o + np.array([-0.2, 0.15])),
        "$(0,\\,0,\\,0)$",
        fontsize=16,
        ha="right",
        va="bottom",
        color=INK,
    )
    ax.text(
        *(P(X, Y, 0) + np.array([0.15, -0.1])),
        "first slice ($z = 0$)",
        fontsize=13,
        color=INK,
        va="top",
    )

    ax.set_xlim(-1.6, X + 3.6)
    ax.set_ylim(-(Y + 1.7), (Z + 2.6) * DEPTH[1] + 0.3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, format="svg", bbox_inches="tight", facecolor="white")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
