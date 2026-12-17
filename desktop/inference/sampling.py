"""메쉬 표면에서 면적에 비례하게 점과 법선을 뽑습니다."""

import numpy as np


def face_normals_areas(v, f):
    """면 법선(단위 벡터, 꼭짓점 순서 기준 오른손 방향)과 면적."""
    v = np.asarray(v, np.float64)
    cr = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    a2 = np.linalg.norm(cr, axis=1)
    n = cr / np.maximum(a2, 1e-12)[:, None]
    return n, 0.5 * a2


def sample_surface(v, f, n_points, rng):
    """면적 비례로 면을 고르고 면 안에서 균일하게 점을 뽑습니다.

    반환: points (n,3) float32, normals (n,3) float32 (뽑힌 면의 법선)
    """
    v = np.asarray(v, np.float64)
    f = np.asarray(f, np.int64)
    n, area = face_normals_areas(v, f)
    ok = area > 0
    f, n, area = f[ok], n[ok], area[ok]
    idx = rng.choice(len(f), n_points, p=area / area.sum())
    r1 = np.sqrt(rng.random(n_points))
    r2 = rng.random(n_points)
    w0, w1, w2 = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
    tri = v[f[idx]]
    p = w0[:, None] * tri[:, 0] + w1[:, None] * tri[:, 1] + w2[:, None] * tri[:, 2]
    return p.astype(np.float32), n[idx].astype(np.float32)
