"""E076. Keep normal displacements small on observed opposing contacts."""
import numpy as np
from bitedata.refine import apply
from .relieve_t017 import linear_system, move, proposals


def contact_step(points, normals, center, h, row, delta):
    j = np.column_stack((normals, np.cross(points-center, normals)))
    system = j.T@j/len(j) + .03*h
    v = np.linalg.solve(system, row)
    return v*(delta/(row@v))


def compare(mesh, pose, warning):
    x = apply(pose, mesh.up)
    center, h, row, delta = linear_system(x, warning)
    control = proposals(mesh.up, pose, warning)
    mask = mesh.evaluate(pose)[1]
    if mask.sum()<18:
        return control
    faces = mesh.lower.closest(x[mask])[1]
    n = mesh.lower.n[faces]
    step = contact_step(x[mask], n, center, h, row, delta)
    return dict(**control, contact=move(pose, center, step))
