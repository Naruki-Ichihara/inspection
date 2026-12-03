"""The 2D slice views keep their pan style: pyvista must not bring back its rotating one."""

import pytest

pytest.importorskip("pyvistaqt")
pytest.importorskip("pytestqt")

from vtkmodules.vtkRenderingCore import vtkImageProperty  # noqa: E402

from inspection.gui.state import ViewerState  # noqa: E402
from inspection.gui.view2d import SliceView  # noqa: E402


@pytest.fixture
def view(qtbot):
    # off_screen=False: only then does pyvista create its interactor wrapper (iren),
    # which re-applies "its" style on a left double click
    v = SliceView(ViewerState(), 0, vtkImageProperty(), off_screen=False)
    qtbot.addWidget(v)
    if v.plotter.iren is None:
        pytest.skip("no on-screen interactor")
    yield v
    v.plotter.close()


def test_double_click_keeps_the_pan_style(view):
    rwi = view.plotter.interactor
    view.plotter.iren._toggle_chart_interaction((5, 5))  # what a left double click runs
    assert rwi.GetInteractorStyle() is view._style
    view.plotter.iren.update_style()
    assert rwi.GetInteractorStyle() is view._style


def test_no_pyvista_key_bindings(view):
    # 'v' would turn the camera isometric (3D), 'q' would close the plotter
    assert not view.plotter.iren._key_press_event_callbacks
