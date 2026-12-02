"""The papers' figure style, for the plots of the Data window.

Taken from the figure scripts of the papers (``figstyle.py`` and ``printfig.py``), so a
histogram saved here can go into a manuscript beside them unchanged:

* :data:`RC`: Arial text with STIX italic maths, ticks inside on all four sides, the
  screen sizes the figures are drawn at (a 7 inch wide figure, 17 to 18 pt text);
* :func:`simple_legend`: white fill, black frame, no shadow;
* :func:`to_print`: the figure brought to its printed width at 1:1, every text set to its
  print size by kind (labels 8 pt, ticks 7 pt, legends 6.5 pt), lines thinned;
* :func:`save`: PNG at 300 dpi, and for ``.eps`` every translucent colour flattened over
  white first (PostScript has no transparency).

Units go in square brackets in the axis labels (``Probability density  [1/deg]``) and the
figures carry no title.
"""

from __future__ import annotations

import os
import re

from matplotlib.collections import Collection
from matplotlib.colors import to_rgba
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

__all__ = ["PALETTE", "RC", "SIZE", "WIDTHS", "save", "simple_legend", "to_print"]

#: Wong's colour-blind safe palette, as in the papers.
PALETTE = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#808080",
    "grey_fill": "#C8C8C8",
}

#: rcParams of the papers' ``use_style()``.
RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "mathtext.default": "it",
    "font.size": 17,
    "axes.titlesize": 18,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 14,
    "axes.linewidth": 0.8,
    "axes.labelpad": 9.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.pad": 7.0,
    "ytick.major.pad": 7.0,
    "xtick.major.size": 5.0,
    "ytick.major.size": 5.0,
    "xtick.top": True,
    "ytick.right": True,
    "savefig.dpi": 300,
}

#: Size the papers draw a single-panel figure at, inches.
SIZE = (7.0, 5.8)

#: Printed widths, mm.
WIDTHS = {"single": 90.0, "double": 190.0}

# print sizes, pt, as printfig
LABEL, TICK, LEGEND, TAG = 8.0, 7.0, 6.5, 9.0
OTHER = 7.0 / 12.0
MIN_TEXT = 6.0
LINE = 0.6
TAG_RE = re.compile(r"^\([a-z]\)$")


def simple_legend(ax, handles=None, loc="best", **kw):
    """A plain legend: white fill, black frame, no shadow, no title."""
    style = dict(
        loc=loc,
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        borderpad=0.5,
        labelspacing=0.35,
        handlelength=1.9,
        handletextpad=0.6,
    )
    style.update(kw)
    legend = ax.legend(**style) if handles is None else ax.legend(handles=handles, **style)
    frame = legend.get_frame()
    frame.set_facecolor("white")
    frame.set_edgecolor(PALETTE["black"])
    frame.set_linewidth(0.8)
    legend.set_zorder(10)
    return legend


def to_print(fig, width_mm: float) -> None:
    """The figure at its printed width, texts at print sizes by kind, lines thinned."""
    from matplotlib.axes._base import _AxesBase as Axes

    w, h = fig.get_size_inches()
    s = width_mm / 25.4 / w
    fig.set_size_inches(w * s, h * s, forward=False)
    axes = list(dict.fromkeys(fig.findobj(Axes)))
    special = {}
    for ax in axes:
        special[id(ax.xaxis.label)] = LABEL
        special[id(ax.yaxis.label)] = LABEL
        ax.tick_params(which="major", labelsize=TICK, length=2.5, width=0.6, pad=2.0)
        ax.tick_params(which="minor", length=1.4, width=0.5)
        ax.xaxis.labelpad = ax.yaxis.labelpad = 2.0
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
        for gl in ax.get_xgridlines() + ax.get_ygridlines():
            gl.set_linewidth(0.4)
    for ax in axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                for t in (tk.label1, tk.label2):
                    special[id(t)] = TICK
    legends = list(fig.findobj(Legend))
    for lg in legends:
        for t in lg.get_texts():
            special[id(t)] = LEGEND
    grid = {id(g) for ax in axes for g in ax.get_xgridlines() + ax.get_ygridlines()}
    for t in fig.findobj(Text):
        if id(t) in special:
            t.set_fontsize(special[id(t)])
        elif TAG_RE.match(t.get_text().strip()):
            t.set_fontsize(TAG)
        elif t.get_text():
            t.set_fontsize(max(MIN_TEXT, t.get_fontsize() * OTHER))
    for ln in fig.findobj(Line2D):
        if id(ln) in grid:
            continue
        ln.set_linewidth(ln.get_linewidth() * LINE)
        ln.set_markersize(ln.get_markersize() * LINE)
        ln.set_markeredgewidth(ln.get_markeredgewidth() * LINE)
    for c in fig.findobj(Collection):
        lw = c.get_linewidths()
        if len(lw):
            c.set_linewidths([x * LINE for x in lw])
    for p in fig.findobj(Patch):
        if p is not fig.patch and not any(p is a.patch for a in axes):
            p.set_linewidth(p.get_linewidth() * LINE)
    for lg in legends:
        _rebuild(lg)  # paddings are laid out in font units: build it again at LEGEND pt


def _rebuild(lg) -> None:
    """The legend again at LEGEND pt, same handles, place and style (as printfig)."""
    ax = lg.axes
    handles, labels = lg.legend_handles, [t.get_text() for t in lg.texts]
    kw = dict(
        loc=lg._loc,
        ncols=lg._ncols,
        fontsize=LEGEND,
        frameon=lg.get_frame_on(),
        fancybox=False,
        borderpad=lg.borderpad,
        labelspacing=lg.labelspacing,
        handlelength=lg.handlelength,
        handletextpad=lg.handletextpad,
        columnspacing=lg.columnspacing,
        borderaxespad=lg.borderaxespad,
    )
    if lg._bbox_to_anchor is not None:
        kw["bbox_to_anchor"] = lg._bbox_to_anchor
    frame = lg.get_frame()
    fc, ec, alpha, z = (
        frame.get_facecolor(),
        frame.get_edgecolor(),
        frame.get_alpha(),
        lg.get_zorder(),
    )
    main = ax.legend_ is lg
    lg.remove()
    if main:
        new = ax.legend(handles=handles, labels=labels, **kw)
    else:
        new = ax.add_artist(Legend(ax, handles, labels, **kw))
    f = new.get_frame()
    f.set_facecolor(fc)
    f.set_edgecolor(ec)
    f.set_alpha(alpha)
    f.set_linewidth(0.6)
    new.set_zorder(z)


def _over_white(c):
    r, g, b, a = to_rgba(c)
    return (a * r + 1.0 - a, a * g + 1.0 - a, a * b + 1.0 - a, 1.0)


def _flatten_alpha(fig) -> None:
    """Every translucent colour as the opaque colour it shows over white."""
    for artist in fig.findobj():
        for getter, setter in (
            ("get_facecolor", "set_facecolor"),
            ("get_edgecolor", "set_edgecolor"),
            ("get_color", "set_color"),
        ):
            if not (hasattr(artist, getter) and hasattr(artist, setter)):
                continue
            try:
                value = getattr(artist, getter)()
                if isinstance(value, str) or (hasattr(value, "__len__") and len(value) == 4):
                    if to_rgba(value)[3] < 1.0:
                        getattr(artist, setter)(_over_white(value))
            except (TypeError, ValueError):
                continue
        if hasattr(artist, "set_alpha") and getattr(artist, "get_alpha", lambda: None)():
            artist.set_alpha(None)


def save(fig, path: str) -> None:
    """Write the figure as the papers do: 300 dpi; ``.eps`` with transparency flattened."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".eps":
        _flatten_alpha(fig)
    fig.savefig(path, dpi=300)
