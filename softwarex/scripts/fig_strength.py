"""Fig. 4: the compressive strength predicted from the measured misalignment (the
composites plugin, :mod:`inspection.plugin.composites.compressive_strength`), ROI 1 of the
Composites A paper's CT. (a) The angle to the mean fiber direction over the ROI (every
voxel of the orientation result); (b) the compressive stress-strain curve predicted from
it (the angles on a grid of ``ANGLE_STEP``), the bundled material ``MATERIAL``, the peak
marked; (c) bending of a symmetric cross-ply laminate ``LAYUP`` (GKM,
:func:`inspection.plugin.composites.gkm.bend`), its misalignment phi0 the standard
deviation of the out-of-plane tilt (x, the stacking direction): the axial stress through
the thickness at kink initiation, the 90 deg plies shaded; (d) its moment-curvature curve
up to kink initiation (marked), per unit width, of the critical mode length
(``BendingResult.curvature`` and ``.moment``). Laid out 2 x 2.

    python fig_strength.py
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figstyle import MM, NPG, WIDTH, save
from inspection.plugin.composites import compressive_strength, gkm, material

SCENE = Path(__file__).resolve().parents[2] / "paper" / "data" / "main.inscene"
RESULT = "Orientation · Box 1"
MATERIAL = "T800SC/DT120"
MEASURED = NPG[0]
ANGLE_STEP = 0.01  # deg, the model's angle grid (the default 0.1 leaves steps in the curve)
HEIGHT = 120.0  # mm
PLY = 0.131  # mm, one ply
LAYUP = [(0, PLY), (90, PLY)] * 4
LAYUP = LAYUP + LAYUP[::-1]  # [0/90]4s, from the compressed face
PLY_SHADE = "#E6E6E6"  # (c): the 90 deg plies
BIN = 0.05  # deg, (a)'s histogram


def angles():
    """The orientation result's angle to the mean direction (deg) and its mask."""
    with zipfile.ZipFile(SCENE) as z:
        info = json.loads(z.read("scene.json"))
        entry = next(r for r in info["results"] if r["name"].startswith(RESULT))
        f = np.load(io.BytesIO(z.read(entry["file"])), allow_pickle=False)
        return f["map_angle"], f["mask"], f["map_tilt_x"]


def main() -> None:
    a, mask, tilt_x = angles()
    m = material.load(MATERIAL)
    settings = compressive_strength.Settings(angle_step=ANGLE_STEP)
    r = compressive_strength.from_angles(m, a, mask=mask, settings=settings)
    print(f"{-r.strength:.0f} MPa at {-100 * r.ultimate_strain:.3f} %")
    phi0 = float(tilt_x[mask].std())
    b = gkm.bend(m, phi0, layup=LAYUP)
    print(f"bending, phi0 {phi0:.3f} deg: surface stress {-b.stress_s:.0f} MPa, strain "
          f"{-100 * b.strain_s:.3f} %, neutral axis {b.neutral_axis:.3f} mm of "
          f"{b.thickness:.3f} mm")

    kap, mom = b.curvature, b.moment
    print(f"moment at kink {mom[-1]:.1f} N mm/mm at {1000 * kap[-1]:.2f} 1/m")
    fig, ((ax, bx), (cx, dx)) = plt.subplots(2, 2, figsize=(WIDTH["double"] * MM, HEIGHT * MM),
                                 layout="constrained")
    v = a[mask]
    edges = np.arange(0, v.max() + BIN, BIN)
    ax.hist(v, bins=edges, density=True, color=MEASURED, alpha=0.5, lw=0)
    ax.set_xlim(0, 3.0)
    ax.set_ylim(0, None)
    ax.set_xlabel("Angle to the mean fiber direction (°)")
    ax.set_ylabel("Probability density (1/°)")
    ax.annotate("(a)", (0, 1), xytext=(0, 3), xycoords="axes fraction",
                textcoords="offset points", ha="left", va="bottom")

    strain, stress = -100 * r.strain, -r.stress
    k = int(np.argmax(stress))
    bx.plot(strain[: k + 1], stress[: k + 1], color=MEASURED)
    bx.plot(strain[k], stress[k], "o", mfc="white", mec=MEASURED, ms=5)
    bx.set_xlim(0, None)
    bx.set_ylim(0, None)
    bx.set_xlabel("Compressive strain (%)")
    bx.set_ylabel("Compressive stress (MPa)")
    bx.annotate("(b)", (0, 1), xytext=(0, 3), xycoords="axes fraction",
                textcoords="offset points", ha="left", va="bottom")
    depth = 0.0
    for angle, t in LAYUP:
        if angle == 90:
            cx.axhspan(depth, depth + t, color=PLY_SHADE, lw=0)
        depth += t
    cx.plot(b.stress, b.depth, color=MEASURED)
    cx.axvline(0, color="black", lw=0.6)
    cx.set_ylim(b.thickness, 0)  # depth downwards from the compressed face
    lim = 1000 * np.ceil(np.abs(b.stress).max() / 1000)
    cx.set_xlim(-lim, lim)
    cx.set_xlabel("Axial stress (MPa)")
    cx.set_ylabel("Depth (mm)")
    cx.text(0.04, 0.04, f"[0/90]$_{{4\\mathrm{{s}}}}$\n$\\varphi_0$ = {phi0:.2f}°",
            transform=cx.transAxes, ha="left", va="bottom")
    cx.annotate("(c)", (0, 1), xytext=(0, 3), xycoords="axes fraction",
                textcoords="offset points", ha="left", va="bottom")
    dx.plot(1000 * kap, mom, color=MEASURED)
    dx.plot(1000 * kap[-1], mom[-1], "o", mfc="white", mec=MEASURED, ms=5)
    dx.set_xlim(0, None)
    dx.set_ylim(0, None)
    dx.set_xlabel("Curvature (1/m)")
    dx.set_ylabel("Moment per unit width (N·m/m)")
    dx.annotate("(d)", (0, 1), xytext=(0, 3), xycoords="axes fraction",
                textcoords="offset points", ha="left", va="bottom")
    for axis in (ax, bx, cx, dx):
        axis.tick_params(direction="in", top=True, right=True)
    save(fig, "fig_strength")


if __name__ == "__main__":
    main()
