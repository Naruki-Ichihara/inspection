"""Fig. 2: the GUI. (a) The main window: slices, the 3D view and the Results panel, here
with an FE mesh of a region, its parts boxed and named; (b), (c) tool windows: InSegt and
the FE mesh generator, in a row over the main window, arrows to them from its Analysis
menu. Screenshots (dark theme) in ``figures/``; both rows to the full width.

    python fig_gui.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image

from figstyle import FIGURES, MM, NPG, WIDTH, save

MAIN = "GUI.png"
TOOLS = ("insegt.png", "mesher.png")
GAP = 3.0  # mm, between the panels
LABEL = 5.0  # mm, over each row for the panel letters
# the main window's parts, boxed and named: (x0, y0, x1, y1) in the screenshot's pixels
# (MAIN, 3840 x 2088), the name in the box's top left corner
PARTS = (
    ((0, 62, 1602, 1058), "Slice normal to z"),
    ((0, 1062, 1602, 2058), "Slice normal to y"),
    ((1625, 62, 3250, 1058), "3D view"),
    ((1625, 1062, 3250, 2058), "Slice normal to x"),
    ((3257, 62, 3840, 2058), "Results panel"),
)
ANALYSIS = (186, 32, 266, 60)  # the Analysis menu, whose tools (plugins) are (b), (c)
BAND = 10.0  # mm, between the tools and the main window: the lines from the menu
BOX = NPG[0]  # the boxes and their names' background
INSET = 8  # px, the boxes drawn this far inside their parts (apart where they meet)


def main() -> None:
    main_img = Image.open(FIGURES / MAIN)
    tools = [Image.open(FIGURES / name) for name in TOOLS]
    width = WIDTH["double"]
    # the tools in a row at one height over the main window, both to the full width
    tool_h = (width - GAP * (len(tools) - 1)) / sum(t.width / t.height for t in tools)
    main_h = width * main_img.height / main_img.width
    main_top = LABEL + tool_h + BAND
    height = main_top + main_h
    fig = plt.figure(figsize=(width * MM, height * MM))
    fx = lambda mm: mm / width
    fy = lambda mm: 1 - mm / height  # from the top

    def panel(img, left, top, w, h, letter):
        ax = fig.add_axes([fx(left), fy(top + h), w / width, h / height])
        ax.imshow(img, interpolation="lanczos")
        ax.set_axis_off()
        ax.set_autoscale_on(False)
        ax.annotate(letter, (0, 1), xytext=(0, 2), xycoords="axes fraction",
                    textcoords="offset points", ha="left", va="bottom")
        return ax

    left, centres = 0.0, []
    for img, letter in zip(tools, "bc"):
        w = tool_h * img.width / img.height
        panel(img, left, LABEL, w, tool_h, f"({letter})")
        centres.append(left + w / 2)
        left += w + GAP
    ax = panel(main_img, 0.0, main_top, width, main_h, "(a)")
    for (x0, y0, x1, y1), name in PARTS:
        ax.add_patch(Rectangle((x0 + INSET, y0 + INSET), x1 - x0 - 2 * INSET,
                               y1 - y0 - 2 * INSET, fill=False, ec=BOX, lw=1.2))
        ax.text(x0 + INSET, y0 + INSET, name, ha="left", va="top", fontsize=8,
                color="white", bbox=dict(boxstyle="square,pad=0.2", fc=BOX, ec="none"))
    # the Analysis menu boxed; from it a line up to a bus, from the bus an arrow up into
    # each tool window, the bus named
    x0, y0, x1, y1 = ANALYSIS
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=BOX, lw=1.2))
    scale = width / main_img.width  # mm per px
    riser = (x0 + x1) / 2 * scale
    menu_top = main_top + y0 * scale
    bus = LABEL + tool_h + BAND / 2
    line = dict(color=BOX, lw=1.2, solid_capstyle="butt")
    fig.add_artist(Line2D([fx(riser)] * 2, [fy(menu_top), fy(bus)], **line))
    fig.add_artist(Line2D([fx(riser), fx(centres[-1])], [fy(bus)] * 2, **line))
    for c in centres:
        fig.add_artist(FancyArrowPatch((fx(c), fy(bus)), (fx(c), fy(LABEL + tool_h)),
                                       transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=8, color=BOX, lw=1.2,
                                       shrinkA=0, shrinkB=0))
    fig.text(fx((centres[0] + centres[-1]) / 2), fy(bus), "Analysis menu: tools (plugins)",
             ha="center", va="center", fontsize=8, color="white",
             bbox=dict(boxstyle="square,pad=0.2", fc=BOX, ec="none"))
    save(fig, "fig_gui", dpi=300)  # screenshots: 300 dpi keeps the PDF small
    print(f"{width:.0f} x {height:.0f} mm")


if __name__ == "__main__":
    main()
