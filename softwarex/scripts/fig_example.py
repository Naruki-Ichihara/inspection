"""Fig. 3: the worked example, ROI 1 of the Composites A paper's CT (its scene,
paper/data/main.inscene). Top: one cross-section (z = ``Z``) through every step: (a) the
CT image, (b) the misalignment angle from the structure tensor, (c) the fiber
probability from InSegt (its model built again from the result's annotations), (d) the
tracked fiber centers with the fiber diameter, (e) the periodic FE mesh. Bottom: (f) the tracked fiber paths and (g) the FE
mesh in 3D (PyVista, off screen). Coordinates in px from the ROI's corner.

    python fig_example.py
"""

from __future__ import annotations

import io
import json
import struct
import zipfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from PIL import Image
from scipy import ndimage
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle
from matplotlib.colors import LinearSegmentedColormap

from figstyle import MM, NPG, WIDTH, save
from inspection.plugin.insegt.segmenter import Segmenter, Settings

SCENE = Path(__file__).resolve().parents[2] / "paper" / "data" / "main.inscene"
WEB = Path(__file__).resolve().parents[2] / "docs" / "static" / "img"  # example{,-dark}.png
WEB_WIDTH = 1600  # px
OUTLINE = "#8C8C8C"  # the ROI outline of (f): visible on white and on a dark page
ROI = "Box 1"
Z = 200  # px: the cross-section of (a)-(e)
FIBRE, MATRIX = NPG[0], "#BFE6F0"  # as the Composites A paper: fibre red, matrix light cyan
EDGE = "#404040"
ANGLE = (0.0, 1.5)  # deg: the misalignment's colour scale
ANGLE_CMAP = "viridis"
PROB_CMAP = LinearSegmentedColormap.from_list(  # (c): clear to fibre red over the CT
    "fibre", [(*to_rgb(FIBRE), 0.0), (*to_rgb(FIBRE), 0.85)])
CENTRE = NPG[2]  # the tracked centres (green)
VIEW = (-0.8, -1.0, 0.55)  # 3D: camera direction from the box centre, (x, y, z)
UP = (-1.0, 0.0, 0.0)  # z to the right, x down (as the Composites A paper's 3D figures)
RESOLUTION = (5200, 1800)
TUBE = 0.4  # the fiber paths' tube radius, of the fiber's
GAP = 2.0  # mm between panels
LABEL = 5.0  # mm over each row for the letters
CBAR = 9.0  # mm under the top row for (b)'s colour bar


# --- the scene (read without loading the volume whole) -----------------------------------

def _info() -> dict:
    with zipfile.ZipFile(SCENE) as z:
        return json.loads(z.read("scene.json"))


def _volume() -> np.ndarray:
    """The volume (z, y, x), memory-mapped: it is stored uncompressed in the zip."""
    with zipfile.ZipFile(SCENE) as z:
        zi = z.getinfo("volume.npy")
    with open(SCENE, "rb") as f:
        f.seek(zi.header_offset)
        head = f.read(30)
        name_len, extra_len = struct.unpack("<HH", head[26:30])
        f.seek(zi.header_offset + 30 + name_len + extra_len)
        version = np.lib.format.read_magic(f)
        read = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = read(f)
        offset = f.tell()
    return np.memmap(SCENE, dtype=dtype, mode="r", shape=shape, offset=offset,
                     order="F" if fortran else "C")


def _result(info: dict, name: str):
    entry = next(r for r in info["results"] if r["name"].startswith(name))
    with zipfile.ZipFile(SCENE) as z:
        f = np.load(io.BytesIO(z.read(entry["file"])), allow_pickle=False)
        data = {k: f[k] for k in f.files}
    return data, json.loads(str(data.pop("meta")))


def fibre_probability(stack, data, params, k):
    """InSegt's fiber probability on slice ``k`` of the ROI's ``stack``, the model built
    again from the result's annotations and settings as the program builds it: the
    classes and a hidden centre class (a disk of 0.2 diameter at each marked fiber), the
    centre class counted as fiber."""
    settings = Settings(sigmas=tuple(params["sigmas"]), branching=params["branching"],
                        layers=params["layers"], patch_size=params["patch_size"],
                        training_samples=params["training_samples"], workers=4)
    n = len(params["classes"])
    seg = Segmenter(stack, n + 1, None, settings)
    d = params["diameter"] or 2.0 * params["min_distance"]
    rad = max(1.0, 0.2 * d)
    h, w = stack.shape[1:]
    rr0, cc0 = np.arange(h)[:, None] + 0.5, np.arange(w)[None, :] + 0.5
    fibre = 1 + params["classes"].index("Fibre")
    training = {}
    centres = data["input_centres"]
    for s, ann in zip(data["input_slices"], data["input_annotations"]):
        lab = ann.copy()
        on = lab == fibre
        for _, r, c in centres[centres[:, 0] == s]:
            lab[((rr0 - r) ** 2 + (cc0 - c) ** 2 <= rad * rad) & on] = n + 1
        training[int(s)] = lab
    seg.set_annotations(training, n_classes=n + 1)
    prob = seg.probabilities(k)
    return prob[..., fibre - 1] + prob[..., n]


# --- panels ----------------------------------------------------------------------------

def image_panel(ax, img, **kw):
    ax.imshow(img, origin="upper", interpolation="nearest", **kw)
    ax.set_axis_off()


def mesh_section(ax, points, cells, material):
    """The mesh cut at z = ``Z`` (px from the ROI's corner), x right and y down as the
    images."""
    grid = pv.UnstructuredGrid(np.hstack([np.full((len(cells), 1), 4), cells]).ravel(),
                               np.full(len(cells), pv.CellType.TETRA, np.uint8), points)
    grid.cell_data["material"] = material
    cut = grid.slice(normal="z", origin=(40, 40, Z + 0.5)).triangulate()
    tri = cut.points[cut.faces.reshape(-1, 4)[:, 1:]][..., :2]
    colours = np.where(cut.cell_data["material"][:, None] == 1, to_rgb(FIBRE), to_rgb(MATRIX))
    ax.add_collection(PolyCollection(tri - 0.5, facecolors=colours, edgecolors=EDGE,
                                     linewidths=0.08))
    ax.set_xlim(-0.5, 79.5)
    ax.set_ylim(79.5, -0.5)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return grid


def look(pl, centre):
    pl.enable_parallel_projection()
    pl.camera.focal_point = centre
    pl.camera.position = centre + 1000 * np.asarray(VIEW) / np.linalg.norm(VIEW)
    pl.camera.up = UP
    pl.reset_camera()
    pl.camera.zoom(1.15)


def crop(img):
    """The RGBA render cut to what is drawn (alpha > 0). The colour of the transparent
    pixels is that of the nearest drawn one, so resampling leaves no fringe at the edges."""
    keep = np.where(img[..., 3] > 0)
    img = img[keep[0].min():keep[0].max() + 1, keep[1].min():keep[1].max() + 1].copy()
    clear = img[..., 3] == 0
    _, (iy, ix) = ndimage.distance_transform_edt(clear, return_indices=True)
    img[..., :3] = img[iy, ix, :3]
    return img


def render_paths(paths, diameter, box):
    """The fiber paths as tubes of a fraction of the diameter, coloured by their angle to
    the paths' mean direction (deg, on (b)'s scale ``ANGLE``); the ROI's outline."""
    pl = pv.Plotter(off_screen=True, window_size=RESOLUTION)
    pl.set_background("white")
    tangents = [np.gradient(p, axis=0) for p in paths]
    tangents = [t / np.linalg.norm(t, axis=1, keepdims=True) for t in tangents]
    mean = np.vstack(tangents).mean(0)
    mean /= np.linalg.norm(mean)
    for p, t in zip(paths, tangents):  # (n, 3): x, y, z
        line = pv.Spline(p, len(p))
        tilt = np.degrees(np.arccos(np.clip(np.abs(t @ mean), 0, 1)))
        line.point_data["tilt"] = tilt
        pl.add_mesh(line.tube(radius=TUBE * diameter / 2, n_sides=12), scalars="tilt",
                    cmap=ANGLE_CMAP, clim=ANGLE, show_scalar_bar=False, ambient=0.3)
    pl.add_mesh(pv.Box(box).outline(), color=OUTLINE, line_width=6)
    look(pl, np.array(pv.Box(box).center))
    img = crop(pl.screenshot(transparent_background=True, return_img=True))
    pl.close()
    return img


def render_mesh(grid, box):
    """The FE mesh's outer surface, fibre and matrix coloured, edges drawn."""
    pl = pv.Plotter(off_screen=True, window_size=RESOLUTION)
    pl.set_background("white")
    material = grid.cell_data["material"]
    for v, colour in ((0, MATRIX), (1, FIBRE)):
        part = grid.extract_cells(np.flatnonzero(material == v)).extract_surface(
            algorithm=None)
        pl.add_mesh(part, color=colour, show_edges=True, edge_color=EDGE, line_width=1.0,
                    ambient=0.35, diffuse=0.7, specular=0.0)
    look(pl, np.array(pv.Box(box).center))
    img = crop(pl.screenshot(transparent_background=True, return_img=True))
    pl.close()
    return img


def web(fig, path, px=WEB_WIDTH, oversample=3) -> None:
    """A transparent PNG ``px`` wide: drawn ``oversample`` times larger, then shrunk with
    premultiplied alpha (Lanczos), so thin lines and the renders' edges stay smooth."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=oversample * px / (fig.get_figwidth()),
                transparent=True)
    img = Image.open(buf).convert("RGBa")
    img = img.resize((px, round(img.height * px / img.width)), Image.LANCZOS)
    img.convert("RGBA").save(path, optimize=True)


def recolour(fig, colour) -> None:
    """Every text, tick and spine of ``fig`` in ``colour``."""
    for t in fig.findobj(mpl.text.Text):
        t.set_color(colour)
    for ax in fig.axes:
        ax.tick_params(colors=colour)
        for spine in ax.spines.values():
            spine.set_edgecolor(colour)


def main() -> None:
    info = _info()
    roi = next(r for r in info["rois"] if r["name"] == ROI)
    (y0, y1), (x0, x1) = roi["y"], roi["x"]
    lo, hi = info["window"]
    ct = np.clip((np.asarray(_volume()[roi["z"][0] + Z, y0:y1, x0:x1], float) - lo)
                 / (hi - lo), 0, 1)
    ori, _ = _result(info, f"Orientation · {ROI}")
    angle = np.where(ori["mask"][Z], ori["map_angle"][Z], np.nan)
    seg, seg_meta = _result(info, f"InSegt · {ROI}")
    stack = np.ascontiguousarray(_volume()[roi["z"][0]:roi["z"][1], y0:y1, x0:x1])
    print("building the InSegt model")
    prob = fibre_probability(stack, seg, seg_meta["params"], Z)
    fib, fib_meta = _result(info, f"Fibres · {ROI}")
    diameter = float(fib_meta["params"]["diameter"])
    pts, off = fib["line_points"], fib["line_offsets"]
    paths = [pts[a:b] for a, b in zip(off[:-1], np.r_[off[1:-1], len(pts)])] if off[-1] < len(
        pts) else [pts[a:b] for a, b in zip(off[:-1], off[1:])]
    # (z, y, x) absolute -> (x, y, z) from the ROI's corner
    paths = [np.c_[p[:, 2] - x0, p[:, 1] - y0, p[:, 0] - roi["z"][0]] for p in paths]
    centres = []
    for p in paths:
        k = int(np.argmin(np.abs(p[:, 2] - (Z + 0.5))))
        if abs(p[k, 2] - (Z + 0.5)) < 1.0:
            centres.append(p[k, :2] - 0.5)  # pixel centres at integers, as the images
    mesh, _ = _result(info, f"FE mesh · {ROI}")
    sp = info["spacing"][0]
    mpts = mesh["mesh_points"] / sp - (x0, y0, roi["z"][0])
    box = (0, x1 - x0, 0, y1 - y0, 0, roi["z"][1] - roi["z"][0])

    width = WIDTH["double"]
    n = 5
    side = (width - (n - 1) * GAP) / n  # mm: the top row's squares
    fig = plt.figure(figsize=(width * MM, 10 * MM))  # height set below
    letters = iter("abcdefg")

    def axes_at(left, top, w, h, total):
        ax = fig.add_axes([left / width, 1 - (top + h) / total, w / width, h / total])
        ax.annotate(f"({next(letters)})", (0, 1), xytext=(0, 2), xycoords="axes fraction",
                    textcoords="offset points", ha="left", va="bottom")
        return ax

    # the 3D renders first: their aspect sets the bottom row's height
    print("rendering the fiber paths")
    paths_img = render_paths(paths, diameter, box)
    print("rendering the mesh")
    grid_holder = {}
    bottom_w = (width - GAP) / 2
    # mesh grid built in mesh_section; build here for the render
    cells = mesh["mesh_cells"]
    grid = pv.UnstructuredGrid(np.hstack([np.full((len(cells), 1), 4), cells]).ravel(),
                               np.full(len(cells), pv.CellType.TETRA, np.uint8), mpts)
    grid.cell_data["material"] = mesh["mesh_material"]
    mesh_img = render_mesh(grid, box)
    grid_holder["grid"] = grid
    bottom_h = max(bottom_w * img.shape[0] / img.shape[1] for img in (paths_img, mesh_img))
    total = LABEL + side + CBAR + LABEL + bottom_h
    fig.set_size_inches(width * MM, total * MM)

    tops = [axes_at(k * (side + GAP), LABEL, side, side, total) for k in range(n)]
    a, b, c, d, e = tops
    image_panel(a, ct, cmap="gray", vmin=0, vmax=1)
    image_panel(b, ct, cmap="gray", vmin=0, vmax=1)
    im = b.imshow(angle, cmap=ANGLE_CMAP, vmin=ANGLE[0], vmax=ANGLE[1], alpha=0.85,
                  interpolation="nearest")
    image_panel(c, ct, cmap="gray", vmin=0, vmax=1)
    c.imshow(prob, cmap=PROB_CMAP, vmin=0, vmax=1, interpolation="nearest")
    image_panel(d, ct, cmap="gray", vmin=0, vmax=1)
    for x, y in centres:
        d.add_patch(Circle((x, y), diameter / 2, fill=False, ec=CENTRE, lw=0.8))
        d.plot(x, y, ".", color=CENTRE, ms=2)
    d.set_xlim(-0.5, 79.5)
    d.set_ylim(79.5, -0.5)
    mesh_section(e, mpts, cells, mesh["mesh_material"])
    for ax, name in zip(tops, ("CT image", "Misalignment", "Fiber probability", "Tracked fibers",
                               "FE mesh")):
        ax.set_title(name, fontsize=10, pad=2)
    # (b)'s colour bar under it
    cax = fig.add_axes([(side + GAP + 0.1 * side) / width, 1 - (LABEL + side + 3.5) / total,
                        0.8 * side / width, 1.6 / total])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Angle to the mean direction (°), (b) and (f)", labelpad=1)
    cb.set_ticks([0, 0.5, 1.0, 1.5])

    top = LABEL + side + CBAR + LABEL
    for k, img in enumerate((paths_img, mesh_img)):
        h = bottom_w * img.shape[0] / img.shape[1]
        ax = axes_at(k * (bottom_w + GAP), top, bottom_w, h, total)
        ax.imshow(img, interpolation="lanczos")
        ax.set_axis_off()
    save(fig, "fig_example", dpi=300)  # images and renders: 300 dpi keeps the PDF small
    # README and docs: transparent, black text, then white for dark themes
    web(fig, WEB / "example.png")
    recolour(fig, "white")
    web(fig, WEB / "example-dark.png")
    print(f"{width:.0f} x {total:.0f} mm, {len(paths)} fibers, {len(centres)} centres at z {Z}")


if __name__ == "__main__":
    main()
