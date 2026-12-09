"""Analysis results kept by the viewer, and how one is drawn over the slices.

Two kinds of result, one run of an analysis on one region each:

* :class:`ResultLayer`: orientation maps, with how they are displayed (which map, colour
  map, range, opacity);
* :class:`LabelLayer`: a segmentation into named classes (InSegt), drawn in the class
  colours;
* :class:`ObjectLayer`: separate objects (Otsu and watershed), one label each, drawn in
  cycling colours;
* :class:`MeshLayer`: a finite-element mesh of fibres and matrix, drawn cut by the slices
  (or, in 3D, as the whole elements the slices reach, or its outer surface);
  :mod:`inspection.gui.mesh_overlay` makes what is drawn.

The Results panel lists them like layers; every visible layer is drawn over the grey
slices, inside its region, in the 2D and 3D views.

:class:`MapImage` shares a map with VTK (no copy) and makes the image slices that draw it.
Voxels outside the region (NaN in a map, label 0) are drawn fully transparent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyvista as pv
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import vtkLookupTable, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkImageData, vtkPolyData
from vtkmodules.vtkRenderingCore import vtkImageProperty, vtkImageSlice, vtkImageSliceMapper
from vtkmodules.vtkRenderingImage import vtkImageStack

from inspection.orientation import OrientationMaps

__all__ = [
    "DEFAULT_DISPLAY",
    "LABELS",
    "LabelLayer",
    "MESH_COLORS",
    "MESH_DRAW",
    "MeshLayer",
    "OBJECT_COLORS",
    "ObjectLayer",
    "MapImage",
    "ResultLayer",
    "SliceStacks",
    "default_range",
    "line_polydata",
    "describe",
]

LABELS = {
    "theta": "Polar angle θ (°)",
    "phi": "Azimuth φ (°)",
    "tilt_x": "Tilt in x (°)",
    "tilt_y": "Tilt in y (°)",
    "angle": "Angle to reference (°)",
    "anisotropy": "Anisotropy",
}

# colour map per map: sequential for magnitudes, diverging for signed tilts, cyclic for phi
DEFAULT_DISPLAY = {
    "theta": "viridis",
    "phi": "twilight",
    "tilt_x": "RdBu_r",
    "tilt_y": "RdBu_r",
    "angle": "viridis",
    "anisotropy": "magma",
}

COLORMAPS = ("viridis", "magma", "cividis", "twilight", "RdBu_r", "coolwarm", "gray", "jet")


def default_range(name: str, stats: dict[str, float]) -> tuple[float, float]:
    """A display range for a map from its statistics."""
    if name == "phi":
        return (-180.0, 180.0)
    if name == "anisotropy":
        return (0.0, 1.0)
    if name in ("tilt_x", "tilt_y"):
        reach = max(abs(stats.get("p5", 0.0)), abs(stats.get("p95", 0.0)), 1.0)
        reach = float(np.ceil(reach))
        return (-reach, reach)
    top = stats.get("p95", 90.0)
    return (0.0, float(max(1.0, np.ceil(top))) if np.isfinite(top) else 90.0)


@dataclass
class ResultLayer:
    """One orientation run on one region, with its display settings."""

    name: str
    region: str
    params: dict
    maps: OrientationMaps
    stats: dict[str, dict[str, float]] = field(default_factory=dict)
    shown: bool = True
    output: str = ""
    colormaps: dict[str, str] = field(default_factory=dict)
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    opacity: float = 1.0
    color: str = "#555555"
    """Colour of the result in plots: its region's colour when it was run."""

    def __post_init__(self):
        if not self.stats:
            self.stats = self.maps.statistics()
        names = list(self.maps.maps)
        if self.output not in names:
            self.output = names[0]
        for name in names:
            self.colormaps.setdefault(name, DEFAULT_DISPLAY[name])
            self.ranges.setdefault(name, default_range(name, self.stats[name]))

    @property
    def colormap(self) -> str:
        return self.colormaps[self.output]

    @property
    def range(self) -> tuple[float, float]:
        return self.ranges[self.output]

    @property
    def nbytes(self) -> int:
        return sum(m.nbytes for m in self.maps.maps.values())


@dataclass
class LabelLayer:
    """A segmentation of one region into named classes."""

    name: str
    region: str
    params: dict
    bounds: tuple[slice, slice, slice]
    """The region's bounding box within the volume, ``(z, y, x)`` slices."""
    labels: np.ndarray
    """``uint8`` labels over the bounding box: 0 none (outside the region, or no class),
    ``1 ... n`` the classes."""
    classes: list[str]
    """Class names, label ``k`` is ``classes[k - 1]``."""
    colors: list[str]
    """Class colours, ``"#rrggbb"``."""
    shown: bool = True
    opacity: float = 0.5
    color: str = "#555555"
    """Colour of the result in lists: its region's colour when it was run."""
    stats: dict[str, dict[str, float]] = field(default_factory=dict)
    """Per class: ``count`` (voxels) and ``fraction`` of the labelled voxels."""
    inputs: dict[str, np.ndarray] | None = None
    """Arrays the run needs to be made again beyond its parameters (InSegt: the
    annotations, :mod:`inspection.gui.runs`), or None."""

    def __post_init__(self):
        if not self.stats:
            counts = np.bincount(self.labels.ravel(), minlength=len(self.classes) + 1)
            total = int(counts[1:].sum())
            for k, name in enumerate(self.classes, start=1):
                n = int(counts[k])
                self.stats[name] = {"count": n, "fraction": n / total if total else np.nan}

    @property
    def nbytes(self) -> int:
        return self.labels.nbytes

    def lookup_table(self) -> vtkLookupTable:
        """Label ``k`` to its class colour; label 0 transparent."""
        n = len(self.classes)
        lut = vtkLookupTable()
        lut.SetNumberOfTableValues(n + 1)
        lut.SetTableRange(-0.5, n + 0.5)  # label k in the middle of entry k
        lut.SetTableValue(0, 0.0, 0.0, 0.0, 0.0)
        for k, c in enumerate(self.colors, start=1):
            q = c.lstrip("#")
            lut.SetTableValue(k, *(int(q[i : i + 2], 16) / 255.0 for i in (0, 2, 4)), 1.0)
        lut.Build()
        return lut


def describe(values: np.ndarray) -> dict[str, float]:
    """``count``, ``mean``, ``std``, ``p5``, ``p50``, ``p95`` of some values."""
    v = np.asarray(values, dtype=np.float64)
    out = {"count": int(v.size)}
    if v.size == 0:
        return out | dict.fromkeys(("mean", "std", "p5", "p50", "p95"), np.nan)
    p5, p50, p95 = np.percentile(v, [5, 50, 95])
    return out | {
        "mean": float(v.mean()),
        "std": float(v.std()),
        "p5": float(p5),
        "p50": float(p50),
        "p95": float(p95),
    }


def _object_colors(n: int = 255) -> np.ndarray:
    """``n`` well separated colours (hue stepped by the golden ratio), RGB in [0, 1]."""
    import colorsys

    hues = (np.arange(n) * 0.618033988749895) % 1.0
    return np.array([colorsys.hsv_to_rgb(h, 0.75, 0.95) for h in hues])


_OBJECT_COLORS = _object_colors()
OBJECT_COLORS = ["#" + "".join(f"{round(255 * v):02x}" for v in c) for c in _OBJECT_COLORS]
"""The object colours, ``"#rrggbb"``: object ``k`` gets ``OBJECT_COLORS[(k - 1) % 255]``."""


@dataclass
class ObjectLayer:
    """Separate objects of one region, one label each (e.g. fibre cross-sections, or
    tracked fibres)."""

    name: str
    region: str
    params: dict
    bounds: tuple[slice, slice, slice]
    """The region's bounding box within the volume, ``(z, y, x)`` slices."""
    labels: np.ndarray
    """``int32`` object labels over the bounding box, 0 in the background."""
    summary: str = ""
    """How the objects were made, for the Results panel (HTML)."""
    lines: tuple[np.ndarray, np.ndarray] | None = None
    """Centre lines (tracked fibres): ``(points, offsets)``, the points ``(P, 3)`` in voxels
    of the volume ``(z, y, x)`` (continuous), line ``i`` (object ``i + 1``) being
    ``points[offsets[i]:offsets[i + 1]]``."""
    draw: str = "voxels"
    """``"voxels"`` (the labels over the slices) or ``"lines"`` (the centre lines, 3D)."""
    inferred: np.ndarray | None = None
    """Per centre-line point: inferred (added to connect a fibre, no cross-section behind
    it), or None if none is."""
    shown: bool = True
    opacity: float = 0.6
    color: str = "#555555"
    """Colour of the result in lists: its region's colour when it was run."""
    stats: dict[str, dict[str, float]] = field(default_factory=dict)
    """Rows of statistics, each ``count``, ``mean``, ``std``, ``p5``, ``p50``, ``p95``;
    by default ``"size (voxels)"`` of the objects. Producers may add rows (see
    :func:`describe`)."""
    inputs: dict[str, np.ndarray] | None = None
    """Arrays the run needs to be made again beyond its parameters, or None."""

    def __post_init__(self):
        if "size (voxels)" not in self.stats:
            sizes = np.bincount(self.labels.ravel())[1:]
            self.stats = {"size (voxels)": describe(sizes[sizes > 0]), **self.stats}
        self._display: np.ndarray | None = None

    @property
    def count(self) -> int:
        return int(self.stats["size (voxels)"]["count"])

    @property
    def display(self) -> np.ndarray:
        """``uint8`` colour index per voxel: 0 background, objects cycle through 1 ... 255."""
        if self._display is None:
            lab = self.labels
            self._display = np.where(lab > 0, (lab - 1) % 255 + 1, 0).astype(np.uint8)
        return self._display

    @property
    def nbytes(self) -> int:
        return self.labels.nbytes + self.labels.size  # labels and their colour index

    def lookup_table(self) -> vtkLookupTable:
        """Colour index to colour; 0 transparent."""
        lut = vtkLookupTable()
        lut.SetNumberOfTableValues(256)
        lut.SetTableRange(-0.5, 255.5)
        lut.SetTableValue(0, 0.0, 0.0, 0.0, 0.0)
        for k, c in enumerate(_OBJECT_COLORS, start=1):
            lut.SetTableValue(k, *c, 1.0)
        lut.Build()
        return lut


MESH_COLORS = {"matrix": "#56B4E9", "fibre": "#E69F00"}
"""Fill colours of the mesh elements, by material."""

MESH_DRAW = {
    "cut": "Cut by the slices",
    "whole": "Whole elements at the slices (3D)",
    "surface": "Outer surface (3D)",
    "cutaway": "Cut away towards the viewer (3D)",
}
"""How a mesh is drawn; the 2D views always show it cut by their slice."""


@dataclass
class MeshLayer:
    """A finite-element mesh (:class:`~inspection.plugin.ud_fiber_track.mesh.FeMesh`) of
    one region, its nodes in physical units of the volume."""

    name: str
    region: str
    params: dict
    bounds: tuple[slice, slice, slice]
    """The box the mesh fills within the volume, ``(z, y, x)`` slices of voxels."""
    mesh: object
    """The :class:`~inspection.plugin.ud_fiber_track.mesh.FeMesh`."""
    summary: str = ""
    """How the mesh was made, for the Results panel (HTML)."""
    draw: str = "cut"
    """A key of :data:`MESH_DRAW`."""
    shown: bool = True
    opacity: float = 0.5
    color: str = "#555555"
    stats: dict[str, dict[str, float]] = field(default_factory=dict)
    inputs: dict[str, np.ndarray] | None = None

    def __post_init__(self):
        self.overlay = None  # MeshOverlay, made when first drawn

    @property
    def nbytes(self) -> int:
        m = self.mesh
        return sum(a.nbytes for a in (m.points, m.cells, m.material, m.fibre, m.direction))


def line_polydata(layer: ObjectLayer, spacing: tuple[float, float, float]):
    """The centre lines of a layer as VTK poly data in world coordinates, each line in its
    object's colour (RGB cell data); lines of fewer than two points are left out."""
    points, offsets = layer.lines
    sizes = np.diff(offsets)
    keep = np.flatnonzero(sizes >= 2)
    data = vtkPolyData()
    if keep.size == 0:
        return data
    sz, sy, sx = spacing
    world = np.column_stack([points[:, 2] * sx, points[:, 1] * sy, points[:, 0] * sz])
    vtk_points = vtkPoints()
    vtk_points.SetData(numpy_to_vtk(np.ascontiguousarray(world, np.float64), deep=True))
    # legacy cell layout: n, i0, ..., i(n-1) for every kept line
    n = sizes[keep]
    cells = np.empty(int(n.sum() + n.size), np.int64)
    heads = np.concatenate([[0], np.cumsum(n + 1)[:-1]])
    cells[heads] = n
    body = np.ones(cells.size, bool)
    body[heads] = False
    cells[body] = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in keep])
    lines = vtkCellArray()
    lines.ImportLegacyFormat(numpy_to_vtkIdTypeArray(cells, deep=True))
    data.SetPoints(vtk_points)
    data.SetLines(lines)
    rgb = (np.round(_OBJECT_COLORS[keep % 255] * 255)).astype(np.uint8)
    colours = numpy_to_vtk(rgb, deep=True)
    colours.SetName("colours")
    data.GetCellData().SetScalars(colours)
    return data


class MapImage:
    """The displayed map of a result as VTK image data, and its look."""

    def __init__(
        self, layer: ResultLayer | LabelLayer | ObjectLayer, spacing: tuple[float, float, float]
    ):
        if isinstance(layer, LabelLayer):
            values, b, name = np.ascontiguousarray(layer.labels), layer.bounds, "labels"
        elif isinstance(layer, ObjectLayer):
            values, b, name = layer.display, layer.bounds, "objects"
        else:
            values = np.ascontiguousarray(layer.maps.maps[layer.output])
            b, name = layer.maps.bounds, layer.output
        self._values = values  # VTK points into this memory
        self.start = tuple(s.start for s in b)
        self.shape = values.shape
        nz, ny, nx = values.shape
        sz, sy, sx = spacing
        image = vtkImageData()
        image.SetDimensions(nx, ny, nz)
        image.SetSpacing(sx, sy, sz)
        z0, y0, x0 = self.start
        image.SetOrigin((x0 + 0.5) * sx, (y0 + 0.5) * sy, (z0 + 0.5) * sz)
        scalars = numpy_to_vtk(values.reshape(-1), deep=False)
        scalars.SetName(name)
        image.GetPointData().SetScalars(scalars)
        self.image = image

        if isinstance(layer, (LabelLayer, ObjectLayer)):
            lut = layer.lookup_table()
        else:
            lut = pv.LookupTable(cmap=layer.colormap)
            lut.scalar_range = layer.range
            lut.nan_color = (0.0, 0.0, 0.0)
            lut.nan_opacity = 0.0  # outside the region
        self.lut = lut
        self.property = vtkImageProperty()
        self.property.SetLookupTable(lut)
        self.property.UseLookupTableScalarRangeOn()
        self.property.SetInterpolationTypeToNearest()
        self.property.SetOpacity(layer.opacity)

    def make_slice(self, axis: int, layer_number: int) -> tuple[vtkImageSlice, vtkImageSliceMapper]:
        mapper = vtkImageSliceMapper()
        (mapper.SetOrientationToZ, mapper.SetOrientationToY, mapper.SetOrientationToX)[axis]()
        mapper.BorderOn()
        mapper.SetInputData(self.image)
        actor = vtkImageSlice()
        actor.SetMapper(mapper)
        prop = vtkImageProperty()
        prop.DeepCopy(self.property)
        prop.SetLayerNumber(layer_number)
        actor.SetProperty(prop)
        return actor, mapper

    def local_index(self, axis: int, index: int) -> int | None:
        """Slice ``index`` of the volume as an index into this map, or ``None`` outside."""
        k = index - self.start[axis]
        return k if 0 <= k < self.shape[axis] else None


class SliceStacks:
    """The grey slice of each axis with the result maps layered over it.

    A ``vtkImageStack`` draws images lying in the same plane in layer order, without the
    flicker of coplanar actors: layer 0 is the grey slice, then one layer per map.
    """

    def __init__(self, renderer, grey: dict[int, vtkImageSlice]):
        self.stacks: dict[int, vtkImageStack] = {}
        for axis, actor in grey.items():
            stack = vtkImageStack()
            stack.AddImage(actor)
            renderer.AddViewProp(stack)
            self.stacks[axis] = stack
        self._overlays: list[tuple[int, MapImage, vtkImageSlice, vtkImageSliceMapper]] = []

    def set_overlays(self, images: list[MapImage]) -> None:
        """Layer these maps over the grey slices (replacing the previous ones)."""
        for axis, _image, actor, _mapper in self._overlays:
            self.stacks[axis].RemoveImage(actor)
        self._overlays = []
        for number, image in enumerate(images, start=1):
            for axis, stack in self.stacks.items():
                actor, mapper = image.make_slice(axis, number)
                actor.SetVisibility(False)
                stack.AddImage(actor)
                self._overlays.append((axis, image, actor, mapper))

    def update(self, slices, visible: dict[int, bool]) -> None:
        """Put each map's slices where the grey slices are; hide them outside the map."""
        for axis, image, actor, mapper in self._overlays:
            k = image.local_index(axis, slices[axis])
            if k is not None:
                mapper.SetSliceNumber(k)
            actor.SetVisibility(k is not None and visible.get(axis, True))
