"""GT-free final displacement guard for exploratory T-017 evaluation."""
import numpy as np

def rigid(t):
    return (t.shape == (4, 4) and np.isfinite(t).all()
            and np.allclose(t[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            and np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5, rtol=0)
            and np.linalg.det(t[:3, :3]) > 0)


def guard(upper, initial, candidate, limit_mm=1.8):
    """Return a pose and sampled RMS displacement; inputs use upper-to-lower mm."""
    upper = np.asarray(upper, dtype=float)
    initial = np.asarray(initial, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    if (upper.ndim != 2 or upper.shape[1:] != (3,) or not len(upper)
            or not np.isfinite(upper).all() or not rigid(initial)
            or not rigid(candidate) or not np.isfinite(limit_mm) or limit_mm < 0):
        raise ValueError('invalid points, rigid pose, or limit')
    before = upper @ initial[:3, :3].T + initial[:3, 3]
    after = upper @ candidate[:3, :3].T + candidate[:3, 3]
    motion = float(np.sqrt(np.mean(np.sum((after - before) ** 2, axis=1))))
    if not np.isfinite(motion):
        raise ValueError('nonfinite displacement')
    fallback = motion > limit_mm
    return (initial.copy() if fallback else candidate.copy()), {
        'fallback': fallback, 'motion_mm': motion, 'limit_mm': limit_mm}
