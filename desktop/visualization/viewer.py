from __future__ import annotations

import numpy as np
import vtkmodules.vtkInteractionStyle
import vtkmodules.vtkRenderingFreeType
import vtkmodules.vtkRenderingOpenGL2
import vtkmodules.vtkRenderingUI  # noqa: F401
from PySide6.QtCore import Qt, Signal
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkFiltersCore import vtkPolyDataNormals
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget
from vtkmodules.vtkRenderingAnnotation import vtkAxesActor, vtkScalarBarActor
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkCellPicker,
    vtkColorTransferFunction,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkTextActor,
)

from .geometry import poly

COLORS = ((0.95, 0.85, 0.69), (0.40, 0.71, 0.99))
VIEWS = {
    "정면": ((0, 0, 1), (0, 1, 0)),
    "왼쪽": ((-1, 0, 0), (0, 1, 0)),
    "오른쪽": ((1, 0, 0), (0, 1, 0)),
    "위": ((0, 1, 0), (0, 0, -1)),
    "아래": ((0, -1, 0), (0, 0, 1)),
}


class Viewer(QVTKRenderWindowInteractor):
    changed = Signal(object)
    committed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.renderer = r = vtkRenderer()
        r.SetBackground(0.065, 0.089, 0.13)
        r.SetBackground2(0.145, 0.195, 0.265)
        r.GradientBackgroundOn()
        window = self.GetRenderWindow()
        window.SetMultiSamples(4)
        window.AddRenderer(r)
        self.iren = window.GetInteractor()
        self.iren.SetInteractorStyle(vtkInteractorStyleTrackballCamera())
        r.GetActiveCamera().ParallelProjectionOn()
        self.marker = vtkOrientationMarkerWidget()
        self.marker.SetOrientationMarker(vtkAxesActor())
        self.marker.SetInteractor(self.iren)
        self.marker.SetViewport(0.015, 0.015, 0.17, 0.17)
        self.marker.EnabledOn()
        self.marker.InteractiveOff()
        self.actors = [None, None]
        self.matrix = np.eye(4)
        self.ghost = vtkActor()
        self.ghost.PickableOff()
        self.ghost.GetProperty().SetColor(0.24, 0.91, 0.63)
        self.ghost.GetProperty().SetOpacity(0.35)
        self.ghost.VisibilityOff()
        r.AddActor(self.ghost)
        self.bar = vtkScalarBarActor()
        self.bar.SetTitle("mm")
        self.bar.SetNumberOfLabels(6)
        self.bar.SetLabelFormat("%.2f")
        self.bar.SetWidth(0.085)
        self.bar.SetHeight(0.44)
        self.bar.SetPosition(0.89, 0.26)
        self.bar.SetVisibility(False)
        r.AddViewProp(self.bar)
        self.empty = vtkTextActor()
        self.empty.SetInput("MAXILLA    /    MANDIBLE")
        self.empty.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        self.empty.SetPosition(0.5, 0.5)
        prop = self.empty.GetTextProperty()
        prop.SetFontSize(20)
        prop.SetJustificationToCentered()
        prop.SetColor(0.48, 0.58, 0.7)
        r.AddViewProp(self.empty)
        self.gizmo = None

    def draw(self) -> None:
        self.renderer.ResetCameraClippingRange()
        self.GetRenderWindow().Render()

    def set_mesh(self, index: int, mesh) -> None:
        if self.actors[index]:
            self.renderer.RemoveActor(self.actors[index])
        data = poly(mesh.points(mesh.initial), mesh.faces)
        normals = vtkPolyDataNormals()
        normals.SetInputData(data)
        normals.SplittingOff()
        normals.ConsistencyOff()
        normals.Update()
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(normals.GetOutput())
        mapper.ScalarVisibilityOff()
        if index == 0:
            overlay = vtkPolyDataMapper()
            overlay.SetInputData(normals.GetOutput())
            overlay.ScalarVisibilityOff()
            self.ghost.SetMapper(overlay)
            self.ghost.VisibilityOff()
        self.actors[index] = actor = vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*COLORS[index])
        prop.SetAmbient(0.22)
        prop.SetDiffuse(0.78)
        prop.SetSpecular(0.15)
        prop.SetSpecularPower(28)
        self.renderer.AddActor(actor)
        self.empty.VisibilityOff()
        self.fit()

    @staticmethod
    def set_matrix(actor: vtkActor, t: np.ndarray) -> None:
        m = vtkMatrix4x4()
        m.DeepCopy(t.ravel())
        actor.SetUserMatrix(m)

    def reference(self, target: np.ndarray | None) -> None:
        if target is not None:
            self.set_matrix(self.ghost, target)
        self.ghost.SetVisibility(target is not None)
        self.draw()

    def pose(self, t: np.ndarray, lower: np.ndarray) -> None:
        self.matrix = t.copy()
        for actor, matrix in zip(self.actors, (t, lower)):
            if actor:
                self.set_matrix(actor, matrix)
        if self.gizmo:
            self.gizmo.update(t)
        self.draw()

    def visibility(self, i: int, show: bool, opacity: float) -> None:
        if self.actors[i]:
            self.actors[i].SetVisibility(show)
            self.actors[i].GetProperty().SetOpacity(opacity)
            if not i and self.gizmo:
                self.gizmo.show(show and self.gizmo.enabled)
            self.draw()

    def fit(self, name: str = "") -> None:
        if name in VIEWS:
            cam = self.renderer.GetActiveCamera()
            cam.SetFocalPoint(0, 0, 0)
            cam.SetPosition(*VIEWS[name][0])
            cam.SetViewUp(*VIEWS[name][1])
        if self.gizmo and self.gizmo.handles[0].GetVisibility():
            bounds = np.array(self.renderer.ComputeVisiblePropBounds()).reshape(3, 2)
            center = self.gizmo.pivot
            span = 1.4 * self.gizmo.radius
            bounds[:, 0] = np.minimum(bounds[:, 0], center - span)
            bounds[:, 1] = np.maximum(bounds[:, 1], center + span)
            self.renderer.ResetCamera(bounds.ravel())
        else:
            self.renderer.ResetCamera()
        self.draw()

    def mouseDoubleClickEvent(self, event):
        picker = vtkCellPicker()
        picker.SetTolerance(0.0005)
        p = event.position() * self.devicePixelRatioF()
        if picker.Pick(
            p.x(), self.GetRenderWindow().GetSize()[1] - p.y() - 1, 0, self.renderer
        ):
            cam = self.renderer.GetActiveCamera()
            target = np.array(picker.GetPickPosition())
            cam.SetPosition(
                *(np.array(cam.GetPosition()) + target - cam.GetFocalPoint())
            )
            cam.SetFocalPoint(*target)
            self.draw()

    def mousePressEvent(self, event):
        if self.gizmo and self.gizmo.press(event):
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.gizmo and self.gizmo.drag:
            self.gizmo.move(event)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.gizmo and self.gizmo.drag:
            self.gizmo.release()
            return
        super().mouseReleaseEvent(event)

    def clear_map(self) -> None:
        for actor in self.actors:
            if actor:
                actor.GetMapper().ScalarVisibilityOff()
        self.bar.VisibilityOff()

    def color(self, jaw: int, values: np.ndarray, low: float, high: float) -> None:
        self.clear_map()
        mapper = self.actors[jaw].GetMapper()
        lut = vtkColorTransferFunction()
        for d, rgb in zip(
            (0, 0.05, 0.2, 0.4, 0.6, 1),
            [
                (0.85, 0, 0.08),
                (1, 0.21, 0.04),
                (1, 0.8, 0),
                (0.1, 0.84, 0.28),
                (0, 0.62, 1),
                (0.1, 0.2, 0.95),
            ],
        ):
            lut.AddRGBPoint(low + d * (high - low), *rgb)
        lut.SetAboveRangeColor(*COLORS[jaw])
        lut.UseAboveRangeColorOn()
        mapper.GetInput().GetPointData().SetScalars(numpy_to_vtk(values, deep=True))
        mapper.SetLookupTable(lut)
        mapper.UseLookupTableScalarRangeOn()
        mapper.SetColorModeToMapScalars()
        mapper.ScalarVisibilityOn()
        self.bar.SetLookupTable(lut)
        self.bar.VisibilityOn()
        self.draw()
