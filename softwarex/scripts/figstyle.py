"""Shared style of the SoftwareX figures (as the Composites A paper's).

Arial 10 pt, npg palette, Elsevier widths (single 90 mm, double 190 mm).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

MM = 1 / 25.4  # inch per mm
WIDTH = {"single": 90.0, "onehalf": 140.0, "double": 190.0}  # mm (Elsevier)
NPG = [
    "#E64B35",  # red
    "#4DBBD5",  # cyan
    "#00A087",  # green
    "#3C5488",  # blue
    "#F39B7F",  # salmon
    "#8491B4",  # grey-blue
    "#91D1C2",  # mint
    "#DC0000",  # dark red
    "#7E6148",  # brown
    "#B09C85",  # beige
]
FIGURES = Path(__file__).resolve().parents[1] / "figures"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.prop_cycle": mpl.cycler(color=NPG),
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save(fig, name: str, dpi: float | None = None) -> None:
    """Write ``figures/<name>.pdf`` and ``.png``; ``dpi`` (default ``savefig.dpi``) also
    sets the resolution of the raster images inside the PDF."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=dpi)
