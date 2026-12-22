"""Contact refinement of the maxilla pose (no learning, model independent).

Port of the research reference bitedata/refine.py (T-015 w07_a15_lp). The numerical
core (signed distances, Welsch/penetration loss, damped point-to-plane Gauss-Newton
with start-pose regularization) is kept line for line so that results match the
reference on identical inputs. Only the mandible moves never; the maxilla pose A maps
maxilla sample points into the frame of the mandible samples.

Objective (maxilla point x_i, nearest mandible point l_j with normal n_j,
r_i = (A x_i - l_j)·n_j, + outside the mandible):
  E(A) = (1/N) Σ_{|A x_i - l_j| < band} ρ(r_i - gap) + λ_t |Δt|² + λ_r |Δθ|²
Points are a ~1 mm surface sample, so 0.1 mm contact is approximate.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

DEFAULTS = {
    "pull": "welsch",
    "sigma": 0.3,
    "sigma0": None,
    "band": 2.0,
    "gap": 0.0,
    "w_pen": 10.0,
    "lam_t": 0.002,
    "lam_r": 2.0,
    "iters": 30,
    "damping": 1e-6,
    "tol": 1e-4,
}


def _sigma(p, it):
    if not p["sigma0"]:
        return p["sigma"]
    f = it / max(p["iters"] - 1, 1)
    return p["sigma0"] * (p["sigma"] / p["sigma0"]) ** f


def _rho_w(r, p, sigma):
    """Per-point loss and IRLS weight (r: signed distance minus gap)."""
    pen = r < 0
    if p["pull"] == "l2":
        rho_out, w_out = r**2, np.ones_like(r)
    else:
        e = np.exp(-((r / sigma) ** 2))
        rho_out, w_out = sigma**2 * (1 - e), e
    return np.where(pen, p["w_pen"] * r**2, rho_out), np.where(pen, p["w_pen"], w_out)


def apply(A, x):
    return np.asarray(x, np.float64) @ A[:3, :3].T + A[:3, 3]


def signed(tree, lp, ln, q):
    d, j = tree.query(q)
    return d, ((q - lp[j]) * ln[j]).sum(1), j


def occlusion_stats(up, lp, ln, A=None, tree=None, near=2.0):
    """Maxilla points → mandible tangent-plane signed distance statistics (mm)."""
    A = np.eye(4) if A is None else A
    tree = tree or cKDTree(lp)
    d, s, _ = signed(tree, lp, ln, apply(A, up))
    m = d < near
    sn = s[m] if m.any() else np.array([np.nan])
    return {
        "near_frac": float(m.mean()),
        "contact_frac": float((m & (np.abs(s) < 0.3)).mean()),
        "pen03_frac": float((m & (s < -0.3)).mean()),
        "pen05_frac": float((m & (s < -0.5)).mean()),
        "s_p01": float(np.percentile(sn, 1)),
        "s_p05": float(np.percentile(sn, 5)),
        "s_p50": float(np.median(sn)),
    }


def energy(up, lp, ln, A, A0, tree, p, c0, sigma=None):
    d, s, _ = signed(tree, lp, ln, apply(A, up))
    m = d < p["band"]
    rho, _ = _rho_w(s[m] - p["gap"], p, sigma or p["sigma"])
    dt = apply(A, c0[None])[0] - apply(A0, c0[None])[0]
    dth = Rotation.from_matrix(A[:3, :3] @ A0[:3, :3].T).as_rotvec()
    return float(rho.sum() / len(up)) + p["lam_t"] * dt @ dt + p[
        "lam_r"
    ] * dth @ dth, int(m.sum())


def refine(up, lp, ln, A0, tree=None, **kw):
    """Minimize the objective from start pose A0. Returns A and an info dict."""
    p = {**DEFAULTS, **kw}
    tree = tree or cKDTree(lp)
    up = np.asarray(up, np.float64)
    c0 = up.mean(0)
    A0 = np.asarray(A0, np.float64)
    A = A0.copy()
    e0, n0 = energy(up, lp, ln, A, A0, tree, p, c0)
    it = 0
    for it in range(p["iters"]):
        q = apply(A, up)
        d, s, j = signed(tree, lp, ln, q)
        m = d < p["band"]
        if m.sum() < 6:
            break
        c = apply(A, c0[None])[0]
        n = ln[j[m]]
        r = s[m] - p["gap"]
        w = _rho_w(r, p, _sigma(p, it))[1] / len(up)
        J = np.hstack([np.cross(q[m] - c, n), n])  # dr/d[ω, τ] about the current centre
        H = (J * w[:, None]).T @ J
        g = (J * w[:, None]).T @ r
        # Start-pose regularization (linearized rotation and translation change).
        dth = Rotation.from_matrix(A[:3, :3] @ A0[:3, :3].T).as_rotvec()
        dt = c - apply(A0, c0[None])[0]
        H[:3, :3] += p["lam_r"] * np.eye(3)
        H[3:, 3:] += p["lam_t"] * np.eye(3)
        g[:3] += p["lam_r"] * dth
        g[3:] += p["lam_t"] * dt
        H += p["damping"] * np.eye(6)
        x = -np.linalg.solve(H, g)
        Rinc = Rotation.from_rotvec(x[:3]).as_matrix()
        step = np.eye(4)
        step[:3, :3] = Rinc
        step[:3, 3] = c + x[3:] - Rinc @ c
        A = step @ A
        if np.linalg.norm(x[:3]) * 30 + np.linalg.norm(x[3:]) < p["tol"]:
            break
    e1, n1 = energy(up, lp, ln, A, A0, tree, p, c0)
    return A, {
        "iters": it + 1,
        "energy0": e0,
        "energy1": e1,
        "n_near0": n0,
        "n_near1": n1,
    }
