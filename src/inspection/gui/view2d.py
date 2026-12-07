"""2D view of one slice, for the four-pane layout.

The slice is drawn from the image the 3D view already holds (no copy) with the same image
property, so the display window is shared. The camera looks along the slice normal with a
parallel projection:

=========  =============  ==============
slice      right          down
=========  =============  ==============
z          ``x``          ``y``
y          ``x``          ``z``
x          ``y``          ``z``
=========  =============  ==============

so the z slice looks exactly like the image in the file. Lines mark where the other two
slices cut this one, and the slider at the right moves this slice. Mouse: left (or
middle) drag moves the image, wheel or right drag zooms; the view never rotates.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QHBoxLayout, QSlider, QWidget
from pyvistaqt import QtInteractor
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkFiltersSources import vtkLineSource
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkImageProperty,
    vtkImageSlice,
    vtkImageSliceMapper,
    vtkPolyDataMapper,
)

from inspection.gui.fonts import font_file
from inspection.gui.results import SliceStacks
from inspection.gui.roi_overlay import polydata
from inspection.gui.state import AXES, ViewerState

__all__ = ["SliceView"]

_BACKGROUND = "#1f1f1f"
_CROSS = (0.8, 0.8, 0.8)  # light grey: the colours are left to the regions
_TEXT = "#d0d0d0"

# per slice axis (0 = z, 1 = y, 2 = x): (direction of projection, view up) in VTK X, Y, Z
_CAMERA = {
    0: ((0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),  # right x, down y
    1: ((0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),  # right x, down z
    2: ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),  # right y, down z
}
# the two in-plane array axes of each view: (horizontal, vertical)
_IN_PLANE = {0: (2, 1), 1: (2, 0), 2: (1, 0)}
_VTK = {0: 2, 1: 1, 2: 0}  # array axis -> VTK coordinate index


def _pan_style(view: SliceView) -> vtkInteractorStyleTrackballCamera:
    """Trackball style with the left button panning instead of rotating.

    An observer on the style replaces its own handler for that event, so a left drag
    starts a pan; the middle button pans and the wheel and right button zoom as usual
    (in parallel projection, by changing the parallel scale). While ``view.drawing`` is
    set, the left button draws instead: its events go to ``view.drawEvent``.
    """
    style = vtkInteractorStyleTrackballCamera()
    pressed = {"draw": False}

    def press(obj, _event):
        interactor = obj.GetInteractor()
        x, y = interactor.GetEventPosition()
        if view.drawing and view.state.volume is not None:
            pressed["draw"] = True
            kind = "double" if interactor.GetRepeatCount() else "press"
            view.drawEvent.emit(view.axis, kind, *view.array_point(x, y))
            return
        obj.FindPokedRenderer(x, y)
        obj.StartPan()

    def move(obj, _event):
        if pressed["draw"]:
            x, y = obj.GetInteractor().GetEventPosition()
            view.drawEvent.emit(view.axis, "move", *view.array_point(x, y))
            return
        obj.OnMouseMove()

    def release(obj, _event):
        if pressed["draw"]:
            pressed["draw"] = False
            x, y = obj.GetInteractor().GetEventPosition()
            view.drawEvent.emit(view.axis, "release", *view.array_point(x, y))
            return
        obj.EndPan()

    style.AddObserver("LeftButtonPressEvent", press)
    style.AddObserver("MouseMoveEvent", move)
    style.AddObserver("LeftButtonReleaseEvent", release)
    return style


class SliceView(QWidget):
    """One orthogonal slice of a :class:`ViewerState`, in 2D."""

    sliceRequested = Signal(int, int)
    """The slider asks for slice ``index`` of ``axis``; the owner updates the state."""
    drawEvent = Signal(int, str, float, float, float)
    """While drawing: ``(view axis, "press" | "move" | "release" | "double", z, y, x)``,
    the point in voxel coordinates of the volume (on this view's slice)."""

    def __init__(
        self,
        state: ViewerState,
        axis: int,
        image_property: vtkImageProperty,
        parent: QWidget | None = None,
        off_screen=None,
    ):
        super().__init__(parent)
        self.state = state
        self.axis = axis
        self.plotter = QtInteractor(self, off_screen=off_screen, auto_update=False)
        self.plotter.set_background(_BACKGROUND)
        self.plotter.enable_parallel_projection()
        self.drawing = False
        self._style = _pan_style(self)  # kept: VTK holds the observers weakly
        self.plotter.interactor.SetInteractorStyle(self._style)
        if self.plotter.iren is not None:
            # pyvista re-applies its own style (a rotating trackball) through
            # update_style(), e.g. on every left double click (chart toggling): register
            # ours as its style so that it is the one re-applied
            self.plotter.iren.style = self._style
            # and drop its key bindings: 'v' turns the camera isometric, 'q' closes
            self.plotter.iren.clear_key_event_callbacks()
        # slice position: first slice at the top
        self.slider = QSlider(Qt.Orientation.Vertical)
        self.slider.setInvertedAppearance(True)
        self.slider.setEnabled(False)
        self.slider.setToolTip(f"Position of the {AXES[axis]} slice")
        self.slider.valueChanged.connect(lambda v: self.sliceRequested.emit(self.axis, v))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.plotter.interactor, 1)
        layout.addWidget(self.slider)

        self.mapper = vtkImageSliceMapper()
        (
            self.mapper.SetOrientationToZ,
            self.mapper.SetOrientationToY,
            self.mapper.SetOrientationToX,
        )[axis]()
        self.mapper.BorderOn()
        self.slice = vtkImageSlice()
        self.slice.SetMapper(self.mapper)
        self.slice.SetProperty(image_property)
        self.slice.SetVisibility(False)
        self.stacks = SliceStacks(self.plotter.renderer, {axis: self.slice})

        # lines where the other two slices cut this one
        self.lines: dict[int, vtkLineSource] = {}
        self.line_actors: dict[int, vtkActor] = {}
        for other in _IN_PLANE[axis]:
            source = vtkLineSource()
            line_mapper = vtkPolyDataMapper()
            line_mapper.SetInputConnection(source.GetOutputPort())
            actor = vtkActor()
            actor.SetMapper(line_mapper)
            actor.GetProperty().SetColor(_CROSS)
            actor.GetProperty().SetOpacity(0.7)
            actor.GetProperty().SetLineWidth(1.0)
            actor.GetProperty().LightingOff()  # flat colour whatever the line direction
            actor.SetVisibility(False)
            actor.PickableOff()
            self.plotter.renderer.AddActor(actor)
            self.lines[other] = source
            self.line_actors[other] = actor
        self._label = None
        self._roi_actors: list[vtkActor] = []

    # --- image ------------------------------------------------------------------------

    def set_image(self, image: vtkImageData | None) -> None:
        """Show ``image`` (shared with the 3D view), or nothing."""
        self.slider.setEnabled(image is not None)
        if image is None:
            self.mapper.RemoveAllInputs()
            self.slice.SetVisibility(False)
            for actor in self.line_actors.values():
                actor.SetVisibility(False)
            self._set_label("")
            self.plotter.render()
            return
        self.mapper.SetInputData(image)
        self.slice.SetVisibility(True)
        for actor in self.line_actors.values():
            actor.SetVisibility(True)
        self.update_slices(render=False)
        self.reset_camera()

    def _set_label(self, text: str) -> None:
        if self._label is not None:
            self.plotter.remove_actor(self._label)
            self._label = None
        if text:
            self._label = self.plotter.add_text(
                text,
                position="upper_left",
                font_size=9,
                color=_TEXT,
                name="label",
                font_file=font_file(),
            )

    def update_slices(self, render: bool = True) -> None:
        """Follow the state's slice indices: this slice, and the lines of the others."""
        if self.state.volume is None:
            return
        s = self.state
        self.mapper.SetSliceNumber(s.slices[self.axis])
        self.stacks.update(s.slices, {self.axis: True})
        self.slider.blockSignals(True)
        self.slider.setRange(0, s.shape[self.axis] - 1)
        self.slider.setValue(s.slices[self.axis])
        self.slider.blockSignals(False)
        ez, ey, ex = s.extent()
        extent = {0: ez, 1: ey, 2: ex}
        # the line lies in the slice plane, just in front of it towards the camera
        depth = (s.slices[self.axis] + 0.5) * s.spacing[self.axis]
        depth -= 1e-3 * max(extent.values()) * _CAMERA[self.axis][0][_VTK[self.axis]]
        h, v = _IN_PLANE[self.axis]
        for other, source in self.lines.items():
            along = v if other == h else h  # a slice normal to h is a line along v
            at = (s.slices[other] + 0.5) * s.spacing[other]
            p0, p1 = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
            for p in (p0, p1):
                p[_VTK[self.axis]] = depth
                p[_VTK[other]] = at
            p1[_VTK[along]] = extent[along]
            source.SetPoint1(p0)
            source.SetPoint2(p1)
        name = AXES[self.axis]
        hn, vn = AXES[h], AXES[v]
        self._set_label(f"{name} = {s.slices[self.axis]}   right {hn}, down {vn}")
        if render:
            self.plotter.render()

    def set_overlays(self, images) -> None:
        """Layer result maps (:class:`MapImage`) over the slice."""
        self.stacks.set_overlays(images)
        if self.state.volume is not None:
            self.stacks.update(self.state.slices, {self.axis: True})
        self.plotter.render()

    def render(self) -> None:
        self.plotter.render()

    def reset_camera(self) -> None:
        """Fit the whole slice, oriented as in the table above."""
        s = self.state
        if s.volume is None:
            return
        ez, ey, ex = s.extent()
        centre = np.array([ex, ey, ez]) / 2.0
        direction, up = _CAMERA[self.axis]
        distance = 2.0 * float(np.linalg.norm([ex, ey, ez]))
        camera = self.plotter.camera
        camera.focal_point = tuple(centre)
        camera.position = tuple(centre - distance * np.array(direction))
        camera.up = up
        h, v = _IN_PLANE[self.axis]
        size = {0: ez, 1: ey, 2: ex}
        width, height = size[h], size[v]
        aspect = max(self.width(), 1) / max(self.height(), 1)
        camera.parallel_scale = 0.52 * max(height, width / aspect)
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    # --- regions ------------------------------------------------------------------------

    def array_point(self, x: int, y: int) -> tuple[float, float, float]:
        """Display pixel ``(x, y)`` -> ``(z, y, x)`` in voxels, on the slice's plane."""
        renderer = self.plotter.renderer
        renderer.SetDisplayPoint(x, y, 0.0)
        renderer.DisplayToWorld()
        wx, wy, wz, w = renderer.GetWorldPoint()
        sz, sy, sx = self.state.spacing
        point = [wz / w / sz, wy / w / sy, wx / w / sx]
        point[self.axis] = self.state.slices[self.axis] + 0.5
        return tuple(point)

    def set_rois(self, outlines: list[tuple[list, str, float]]) -> None:
        """Draw region outlines: ``(polylines in world coordinates, colour, line width)``."""
        for actor in self._roi_actors:
            self.plotter.renderer.RemoveActor(actor)
        self._roi_actors = []
        sign = _CAMERA[self.axis][0][_VTK[self.axis]]
        for polylines, colour, width in outlines:
            if not polylines:
                continue
            lifted = []
            for line in polylines:  # just in front of the slice, towards the camera
                line = line.copy()
                line[:, _VTK[self.axis]] -= 2e-3 * sign * self._depth_scale()
                lifted.append(line)
            mapper = vtkPolyDataMapper()
            mapper.SetInputData(polydata(lifted))
            actor = vtkActor()
            actor.SetMapper(mapper)
            prop = actor.GetProperty()
            prop.SetColor(QColor(colour).getRgbF()[:3])
            prop.SetLineWidth(width)
            prop.LightingOff()
            actor.PickableOff()
            self.plotter.renderer.AddActor(actor)
            self._roi_actors.append(actor)
        self.plotter.render()

    def mesh_lift(self) -> float:
        """How far in front of the slice (towards the camera) to draw a mesh cut, along the
        slice's VTK coordinate."""
        return -2e-3 * _CAMERA[self.axis][0][_VTK[self.axis]] * self._depth_scale()

    def set_meshes(self, actors: list) -> None:
        """Draw finite-element mesh cuts: actors from
        :func:`~inspection.gui.mesh_overlay.mesh_actor` (replacing the previous ones)."""
        for actor in getattr(self, "_mesh_actors", []):
            self.plotter.renderer.RemoveActor(actor)
        self._mesh_actors = list(actors)
        for actor in self._mesh_actors:
            self.plotter.renderer.AddActor(actor)
        self.plotter.render()

    def _depth_scale(self) -> float:
        return max(self.state.extent()) if self.state.volume is not None else 1.0

    def close(self) -> bool:
        self.plotter.close()
        return super().close()
