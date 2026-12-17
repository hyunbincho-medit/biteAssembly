"""Bite coordinates. Adapted from bitedata.sampling, poses and garf_common."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Sample:
    xyz: np.ndarray
    normals: np.ndarray
    scale: np.ndarray
    centers: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def matrix(self, pose: np.ndarray) -> np.ndarray:
        t = np.eye(4)
        t[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        t[:3, 3] = pose[:3] + self.centers[0] - t[:3, :3] @ self.centers[1]
        return t

    def to_mm(self, t: np.ndarray) -> np.ndarray:
        return np.linalg.inv(self.lower) @ t @ self.upper


def normalize(
    points: np.ndarray, normals: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> Sample:
    p = points.astype(np.float64)
    centers = p.mean(1)
    p -= centers[:, None, :]
    scale = np.abs(p).max((1, 2))
    if (scale <= 0).any() or not np.isfinite(p).all() or not np.isfinite(normals).all():
        raise ValueError("유효한 두 턱의 좌표와 법선이 필요합니다.")
    return Sample(
        (p / scale[:, None, None]).reshape(-1, 3).astype("f"),
        normals.reshape(-1, 3).astype("f"),
        scale[:, None].astype("f"),
        centers,
        lower,
        upper,
    )


def prepare(lower: tuple, upper: tuple, seed: int = 0) -> Sample:
    from .sampling import sample_surface

    rng = np.random.default_rng(seed)
    samples = [sample_surface(v, f, 8192, rng) for v, f in (lower, upper)]
    rng = np.random.default_rng(seed)
    rng.random()  # full/cut selection in sample_pair
    indices = [rng.choice(8192, 2500, replace=False) for _ in samples]
    points, normals, transforms = [], [], []
    for (p, n), ids in zip(samples, indices):
        p = p[ids].astype(float)
        r = Rotation.random(random_state=rng).as_matrix()
        a = np.eye(4)
        a[:3, :3] = r / 50.0
        a[:3, 3] = (rng.uniform(-10, 10, 3) - r @ p.mean(0)) / 50.0
        transforms.append(a)
        points.append((p @ a[:3, :3].T + a[:3, 3]).astype("f"))
        normals.append(n[ids].astype(float) @ r.T)
    return normalize(np.stack(points), np.stack(normals), *transforms)
