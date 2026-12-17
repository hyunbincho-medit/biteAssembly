"""Axis handles picked in logical screen coordinates, independent of model tessellation."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkRenderingCore import vtkActor, vtkCoordinate, vtkPolyDataMapper

from core.transforms import adjust


class Gizmo:
    def __init__(self, view, center: np.ndarray, radius: float):
        self.view, self.center, self.radius = view, center, radius
        self.enabled = False
        self.drag = None
        self.handles = []
        self.coords = []
        self.pivot = center.copy()
        self.coord = vtkCoordinate()
        self.coord.SetCoordinateSystemToWorld()
        for i in range(6):
            axis = i % 3
            if i < 3:
                p = np.array(
                    [
                        [0.18, 0, 0],
                        [1.38, 0, 0],
                        [1.26, 0.055, 0],
                        [1.38, 0, 0],
                        [1.26, -0.055, 0],
                        [1.38, 0, 0],
                        [1.26, 0, 0.055],
                        [1.38, 0, 0],
                        [1.26, 0, -0.055],
                    ]
                )
            else:
                a = np.linspace(0, 2 * np.pi, 97)
                p = np.stack([np.zeros_like(a), np.cos(a), np.sin(a)], axis=1)
            p = np.roll(p, axis, axis=1) * radius
            self.coords.append(p)
            data = vtkPolyData()
            pts = vtkPoints()
            pts.SetData(numpy_to_vtk(p, deep=True))
            data.SetPoints(pts)
            lines = vtkCellArray()
            lines.InsertNextCell(len(p))
            for j in range(len(p)):
                lines.InsertCellPoint(j)
            data.SetLines(lines)
            mapper = vtkPolyDataMapper()
            mapper.SetInputData(data)
            actor = vtkActor()
            actor.SetMapper(mapper)
            actor.SetUseBounds(False)
            actor.PickableOff()
            actor.GetProperty().SetColor(
                *[(1, 0.25, 0.27), (0.25, 1, 0.55), (0.23, 0.6, 1)][axis]
            )
            actor.GetProperty().SetLineWidth(4 if i < 3 else 2.5)
            actor.GetProperty().LightingOff()
            view.renderer.AddActor(actor)
            self.handles.append(actor)
        self.update(view.matrix)
        self.show(False)

    def remove(self):
        for actor in self.handles:
            self.view.renderer.RemoveActor(actor)

    def show(self, enabled: bool):
        for actor in self.handles:
            actor.SetVisibility(enabled)

    def update(self, pose: np.ndarray):
        self.pivot = pose[:3, :3] @ self.center + pose[:3, 3]
        for actor in self.handles:
            actor.SetPosition(*self.pivot)

    def project(self, p: np.ndarray) -> np.ndarray:
        self.coord.SetValue(*p)
        x, y = self.coord.GetComputedDoubleDisplayValue(self.view.renderer)
        return (
            np.array([x, self.view.GetRenderWindow().GetSize()[1] - y])
            / self.view.devicePixelRatioF()
        )

    def press(self, e) -> bool:
        if (
            not self.handles[0].GetVisibility()
            or e.button() != Qt.MouseButton.LeftButton
        ):
            return False
        start = np.array(e.position().toTuple())
        best = 9.0
        hit = None
        for i, points in enumerate(self.coords):
            path = np.array([self.project(p + self.pivot) for p in points])
            line = np.diff(path, axis=0)
            delta = start - path[:-1]
            t = ((line * delta).sum(1) / np.maximum((line**2).sum(1), 1e-8)).clip(0, 1)
            dist = np.linalg.norm(delta - line * t[:, None], axis=1)
            j = int(np.argmin(dist))
            if dist[j] >= best:
                continue
            if i < 3:
                tangent = (path[1] - path[0]) / (1.2 * self.radius)
            else:
                tangent = line[j] / (360.0 / 96.0)
            if np.linalg.norm(tangent) < 0.1:
                continue
            best = dist[j]
            hit = (i, start, tangent, self.pivot.copy(), self.view.matrix.copy())
        self.drag = hit
        return hit is not None

    def move(self, e):
        i, start, d, pivot, pose = self.drag
        k = (np.array(e.position().toTuple()) - start) @ d / (d @ d)
        if e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            k *= 0.1
        delta = np.zeros(6)
        delta[i] = k
        self.view.changed.emit(adjust(pose, pivot, delta[:3], delta[3:]))

    def release(self):
        self.drag = None
        self.view.committed.emit(self.view.matrix.copy())
