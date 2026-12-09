"""What a finite-element mesh result (:class:`~inspection.gui.results.MeshLayer`) draws
over the slices, as VTK poly data in world coordinates.

The mesh's nodes are already in world coordinates (physical units, ``(x, y, z)``, voxel
``(k, j, i)`` occupying ``[i, i+1] sx × ...``), so nothing is moved. Three ways to draw it:

* **cut**: the section of every element the slice plane reaches, a triangle or a
  quadrilateral each, in the slice's plane (2D and 3D);
* **whole**: those elements whole, without cutting them: the outer faces of the layer of
  elements across the plane (3D);
* **surface**: the outer faces of the whole mesh (3D);
* **cutaway**: the mesh with the corner towards the viewer cut out at the slices shown
  (the part on the viewer's side of every one of them), so the slices show in that corner
  and the mesh around it; the elements at the planes whole, in their own shapes (3D).

Each face is filled in its material's colour (:data:`~inspection.gui.results.MESH_COLORS`)
and its edges are drawn, so the elements show. Quadratic elements are drawn by their
corners. The elements reaching a plane are found from their extent along each axis, kept
per mesh, so moving a slice costs about the number of elements cut, not the whole mesh.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtGui import QColor
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

from inspection.gui.results import MESH_COLORS, MeshLayer

__all__ = ["MeshOverlay", "mesh_actor", "overlay"]

_EDGES = (0.15, 0.15, 0.15)
_FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])  # of a tetrahedron
_CHUNK = 1 << 20  # elements at a time, to keep the corner arrays small


def _rgb() -> np.ndarray:
    """Fill colour per material (0 matrix, 1 fibre), ``(2, 3)`` uint8."""
    return np.array(
        [
            [round(255 * c) for c in QColor(MESH_COLORS[m]).getRgbF()[:3]]
            for m in ("matrix", "fibre")
        ],
        np.uint8,
    )


def _polydata(points: np.ndarray, polys: list[np.ndarray], material: np.ndarray) -> vtkPolyData:
    """Poly data of ``points (P, 3)`` and polygons (index arrays ``(K, n)`` per corner
    count, in the order of ``material``), each in its material's colour."""
    data = vtkPolyData()
    if not polys or sum(len(p) for p in polys) == 0:
        return data
    vtk_points = vtkPoints()
    vtk_points.SetData(numpy_to_vtk(np.ascontiguousarray(points, np.float64), deep=True))
    legacy = np.concatenate(
        [np.column_stack([np.full(len(p), p.shape[1]), p]).ravel() for p in polys if len(p)]
    ).astype(np.int64)
    cells = vtkCellArray()
    cells.ImportLegacyFormat(numpy_to_vtkIdTypeArray(legacy, deep=True))
    data.SetPoints(vtk_points)
    data.SetPolys(cells)
    colours = numpy_to_vtk(np.ascontiguousarray(_rgb()[material]), deep=True)
    colours.SetName("colours")
    data.GetCellData().SetScalars(colours)
    return data


def _outer_faces(cells: np.ndarray, material: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The faces of ``cells (M, 4)`` that belong to one element only, ``(F, 3)``, and the
    material of their element."""
    faces = cells[:, _FACES].reshape(-1, 3)
    owner = np.repeat(np.arange(len(cells)), 4)
    key = np.sort(faces, axis=1).astype(np.int64)
    n = int(cells.max()) + 1 if len(cells) else 1
    if n < 2**21:  # three indices in one integer
        packed = (key[:, 0] << 42) | (key[:, 1] << 21) | key[:, 2]
    else:
        packed = np.ascontiguousarray(key).view([("", np.int64)] * 3).ravel()
    _, first, counts = np.unique(packed, return_index=True, return_counts=True)
    once = first[counts == 1]
    return faces[once], material[owner[once]]


class MeshOverlay:
    """The geometry a mesh draws, for any slice: made once per mesh."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.cells = np.ascontiguousarray(mesh.cells[:, :4])
        m = len(self.cells)
        self.lo = np.empty((m, 3), np.float32)  # extent of each element per coordinate
        self.hi = np.empty((m, 3), np.float32)
        for a in range(3):
            for s in range(0, m, _CHUNK):
                c = mesh.points[self.cells[s : s + _CHUNK], a]
                self.lo[s : s + _CHUNK, a] = c.min(axis=1)
                self.hi[s : s + _CHUNK, a] = c.max(axis=1)
        self._surface: vtkPolyData | None = None

    def reaching(self, axis: int, value: float) -> np.ndarray:
        """Indices of the elements the plane ``coordinate[axis] = value`` (0 x, 1 y, 2 z)
        may cut (their extent, in single precision, includes it)."""
        return np.flatnonzero((self.lo[:, axis] <= value) & (self.hi[:, axis] >= value))

    def cut(self, axis: int, value: float, lift: float = 0.0) -> vtkPolyData:
        """The section by the plane ``coordinate[axis] = value``, drawn at
        ``value + lift`` (in front of the slice image)."""
        near = self.reaching(axis, value)
        if near.size == 0:
            return vtkPolyData()
        polys, material = self.mesh.section(value, axis=axis, among=near)
        if len(polys) == 0:
            return vtkPolyData()
        plane = [a for a in range(3) if a != axis]
        k = len(polys)
        points = np.full((k, 4, 3), value + lift)
        points[..., plane[0]] = polys[..., 0]
        points[..., plane[1]] = polys[..., 1]
        quad = ~np.isnan(polys[:, 3, 0])
        index = np.arange(4 * k).reshape(k, 4)
        points = np.nan_to_num(points.reshape(-1, 3))  # unused fourth corners of triangles
        order = np.concatenate([np.flatnonzero(~quad), np.flatnonzero(quad)])
        return _polydata(points, [index[~quad, :3], index[quad]], material[order])

    def whole(self, axis: int, value: float) -> vtkPolyData:
        """The elements the plane reaches, whole: their outer faces."""
        near = self.reaching(axis, value)
        if near.size == 0:
            return vtkPolyData()
        faces, material = _outer_faces(self.cells[near], self.mesh.material[near])
        return self._faces(faces, material)

    def cutaway(self, values: list[float | None], sides: list[int]) -> vtkPolyData:
        """The mesh with the corner cut out that lies on the near side of every plane
        ``coordinate = values`` (x, y, z; None: not limited); ``sides`` gives the side kept
        of each, -1 the low side, +1 the high one. The elements reaching a kept side of
        any plane are drawn whole, not cut: the outer faces of that block, so the elements
        at the planes show their own shapes."""
        limits = [(a, v, sides[a]) for a, v in enumerate(values) if v is not None]
        if not limits:
            return self.surface()
        keep = np.zeros(len(self.cells), bool)
        for a, v, side in limits:
            keep |= self.lo[:, a] < v if side < 0 else self.hi[:, a] > v
        among = np.flatnonzero(keep)
        if among.size == 0:
            return vtkPolyData()
        return self._faces(*_outer_faces(self.cells[among], self.mesh.material[among]))

    def surface(self) -> vtkPolyData:
        """The outer faces of the whole mesh (made once)."""
        if self._surface is None:
            self._surface = self._faces(*_outer_faces(self.cells, self.mesh.material))
        return self._surface

    def _faces(self, faces: np.ndarray, material: np.ndarray) -> vtkPolyData:
        used, local = np.unique(faces, return_inverse=True)
        return _polydata(self.mesh.points[used], [local.reshape(-1, 3)], material)


def overlay(layer: MeshLayer) -> MeshOverlay:
    """The layer's overlay geometry, made on first use."""
    if layer.overlay is None or layer.overlay.mesh is not layer.mesh:
        layer.overlay = MeshOverlay(layer.mesh)
    return layer.overlay


def mesh_actor(data: vtkPolyData, opacity: float, flat: bool) -> vtkActor:
    """An actor drawing mesh faces in their colours with their edges; ``flat``: no
    lighting (sections), else lit (3D faces)."""
    mapper = vtkPolyDataMapper()
    mapper.SetInputData(data)
    mapper.SetScalarModeToUseCellData()
    mapper.SetColorModeToDirectScalars()
    mapper.ScalarVisibilityOn()
    # in front of the slice images lying in the same plane
    mapper.SetResolveCoincidentTopologyToPolygonOffset()
    mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2.0, -8.0)
    mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-3.0, -12.0)
    actor = vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetOpacity(opacity)
    prop.EdgeVisibilityOn()
    prop.SetEdgeColor(_EDGES)
    prop.SetLineWidth(1.0)
    if flat:
        prop.LightingOff()
    actor.PickableOff()
    return actor
