"""3D view: the three orthogonal slices placed in space, with an outline and axes.

Axes map one to one onto VTK, X = ``x``, Y = ``y``, Z = ``z``, as in
:func:`inspection.io.write_vti`; voxel ``(k, j, i)`` occupies
``[i, i+1] sx × [j, j+1] sy × [k, k+1] sz``. The camera keeps ``y`` pointing down the
screen, like an image viewer.

The volume is shared with VTK without a copy, and each slice is drawn by an image slice
mapper (one texture per slice, nearest-neighbour), so moving a slice costs about the same
for a 27 GB volume as for a small one.
"""

from __future__ import annotations

import numpy as np
import pyvista as pv
from PySide6.QtWidgets import QVBoxLayout, QWidget
from pyvistaqt import QtInteractor
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkRenderingCore import vtkImageProperty, vtkImageSlice, vtkImageSliceMapper

from inspection.gui.state import ViewerState

__all__ = ["Viewer3D"]

_BACKGROUND = "#1f1f1f"
_OUTLINE = "#9a9a9a"
_VIEW_UP = (0.0, -1.0, 0.0)  # y down the screen
_VIEW_DIR = np.array([1.0, -0.8, -1.4])  # from the focal point towards the camera
_VIEW_DIR /= np.linalg.norm(_VIEW_DIR)


def _vtk_image(state: ViewerState) -> tuple[vtkImageData, np.ndarray]:
    """The state's volume as VTK image data sharing its memory.

    Returns the image and the flat array it points into; the caller keeps the array alive.
    """
    nz, ny, nx = state.shape
    sz, sy, sx = state.spacing
    flat = np.ascontiguousarray(state.volume).reshape(-1)  # a view unless already strided
    image = vtkImageData()
    image.SetDimensions(nx, ny, nz)
    image.SetSpacing(sx, sy, sz)
    image.SetOrigin(0.5 * sx, 0.5 * sy, 0.5 * sz)  # points are voxel centres
    scalars = numpy_to_vtk(flat, deep=False)
    scalars.SetName("intensity")
    image.GetPointData().SetScalars(scalars)
    return image, flat


class Viewer3D(QWidget):
    """Orthogonal slices of a :class:`ViewerState` in an interactive 3D scene."""

    def __init__(self, state: ViewerState, parent: QWidget | None = None, off_screen=None):
        super().__init__(parent)
        self.state = state
        self.plotter = QtInteractor(self, off_screen=off_screen, auto_update=False)
        self.plotter.set_background(_BACKGROUND)
        self.plotter.add_axes(xlabel="x", ylabel="y", zlabel="z", line_width=3)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plotter.interactor)

        self.property = vtkImageProperty()
        self.property.SetInterpolationTypeToNearest()
        self._image: vtkImageData | None = None
        self._flat: np.ndarray | None = None  # memory shared with self._image
        self.mappers: list[vtkImageSliceMapper] = []
        self.slices: list[vtkImageSlice] = []
        for axis in range(3):
            mapper = vtkImageSliceMapper()
            # axis 0 of the array is VTK Z, axis 2 is VTK X
            (mapper.SetOrientationToZ, mapper.SetOrientationToY, mapper.SetOrientationToX)[axis]()
            mapper.BorderOn()  # draw the edge pixels whole, so slices fill the outline
            actor = vtkImageSlice()
            actor.SetMapper(mapper)
            actor.SetProperty(self.property)
            actor.SetVisibility(False)
            self.plotter.renderer.AddViewProp(actor)
            self.mappers.append(mapper)
            self.slices.append(actor)

    # --- building the scene -----------------------------------------------------------

    def reload(self) -> None:
        """Rebuild the scene for the state's current volume and reset the camera."""
        self.plotter.remove_actor("outline")
        if self.state.volume is None:
            self._image = self._flat = None
            for actor in self.slices:
                actor.SetVisibility(False)
            self.plotter.render()
            return
        self._image, self._flat = _vtk_image(self.state)
        for mapper in self.mappers:
            mapper.SetInputData(self._image)
        ez, ey, ex = self.state.extent()
        box = pv.Box(bounds=(0.0, ex, 0.0, ey, 0.0, ez))
        self.plotter.add_mesh(box.outline(), color=_OUTLINE, name="outline", pickable=False)
        for axis in range(3):
            self.mappers[axis].SetSliceNumber(self.state.slices[axis])
        self.update_window(render=False)
        self.update_visibility(render=False)
        self.reset_camera()

    def reset_camera(self) -> None:
        """Oblique view of the whole volume, ``y`` down the screen."""
        if self.state.volume is None:
            return
        ez, ey, ex = self.state.extent()
        centre = np.array([ex, ey, ez]) / 2.0
        distance = 2.2 * float(np.linalg.norm([ex, ey, ez]))
        self.plotter.camera_position = [
            tuple(centre + distance * _VIEW_DIR),
            tuple(centre),
            _VIEW_UP,
        ]
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    # --- updates from the state -------------------------------------------------------

    def update_slice(self, axis: int) -> None:
        """Move one slice to the state's index for it."""
        if self._image is None:
            return
        self.mappers[axis].SetSliceNumber(self.state.slices[axis])
        self.plotter.render()

    def update_window(self, render: bool = True) -> None:
        """Apply the state's display window to all slices."""
        lo, hi = self.state.window
        self.property.SetColorWindow(hi - lo)
        self.property.SetColorLevel(0.5 * (lo + hi))
        if render:
            self.plotter.render()

    def update_visibility(self, render: bool = True) -> None:
        has = self._image is not None
        for actor, shown in zip(self.slices, self.state.visible, strict=True):
            actor.SetVisibility(has and shown)
        if render:
            self.plotter.render()

    def close(self) -> bool:
        self.plotter.close()
        return super().close()
