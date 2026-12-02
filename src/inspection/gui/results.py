"""Analysis results kept by the viewer, and how one is drawn over the slices.

A :class:`ResultLayer` is one run of an analysis on one region: its parameters, its maps
and how they are displayed (which map, colour map, range, opacity). The Results panel
lists them like layers; every visible layer is drawn over the grey slices, inside its
region, in the 2D and 3D views.

:class:`MapImage` shares a map with VTK (no copy) and makes the image slices that draw it.
Voxels outside the region are NaN, drawn fully transparent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyvista as pv
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkRenderingCore import vtkImageProperty, vtkImageSlice, vtkImageSliceMapper
from vtkmodules.vtkRenderingImage import vtkImageStack

from inspection.orientation import OrientationMaps

__all__ = [
    "DEFAULT_DISPLAY",
    "LABELS",
    "MapImage",
    "ResultLayer",
    "SliceStacks",
    "default_range",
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


class MapImage:
    """The displayed map of a :class:`ResultLayer` as VTK image data, and its look."""

    def __init__(self, layer: ResultLayer, spacing: tuple[float, float, float]):
        values = np.ascontiguousarray(layer.maps.maps[layer.output])
        self._values = values  # VTK points into this memory
        b = layer.maps.bounds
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
        scalars.SetName(layer.output)
        image.GetPointData().SetScalars(scalars)
        self.image = image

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
