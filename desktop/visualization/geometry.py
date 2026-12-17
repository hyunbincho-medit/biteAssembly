import numpy as np
from vtkmodules.util.numpy_support import (
    numpy_to_vtk,
    numpy_to_vtkIdTypeArray,
    vtk_to_numpy,
)
from vtkmodules.vtkCommonCore import vtkDoubleArray, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance


def poly(points: np.ndarray, faces: np.ndarray) -> vtkPolyData:
    data = vtkPolyData()
    coords = vtkPoints()
    coords.SetData(numpy_to_vtk(np.ascontiguousarray(points), deep=True))
    data.SetPoints(coords)
    cells = vtkCellArray()
    cells.SetData(
        3,
        numpy_to_vtkIdTypeArray(
            np.ascontiguousarray(faces.ravel(), dtype=np.int64), deep=True
        ),
    )
    data.SetPolys(cells)
    return data


def distance(points: np.ndarray, target: np.ndarray, faces: np.ndarray) -> np.ndarray:
    implicit = vtkImplicitPolyDataDistance()
    implicit.SetInput(poly(target, faces))
    result = vtkDoubleArray()
    implicit.EvaluateFunction(numpy_to_vtk(np.ascontiguousarray(points)), result)
    return np.abs(vtk_to_numpy(result))
