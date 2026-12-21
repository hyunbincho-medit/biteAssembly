"""T-007 full baseline. Only independent geometry and predicted upper -> lower in mm."""
import numpy as np
from bitedata import refine as rf

W07 = dict(sigma=.7, sigma0=1.5, band=3., lam_t=.001, lam_r=1.)


def rigid(t):
    return (t.shape == (4, 4) and np.isfinite(t).all()
            and np.allclose(t[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            and np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5, rtol=0)
            and np.linalg.det(t[:3, :3]) > 0)


def predict(upper, lower, normals, initial):
    if not rigid(initial):
        return initial.copy(), {'reason': 'invalid_input'}
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    if not np.all(lengths > 0):
        return initial.copy(), {'reason': 'invalid_normal'}
    result, info = rf.refine(upper, lower, normals / lengths, initial, **W07)
    if not rigid(result):
        return initial.copy(), {'reason': 'invalid_output'}
    return result, info
