"""후처리 정밀 맞춤: 모델이 낸 상악 자세를 교합 접촉 기준으로 조금씩 고칩니다 (학습 없음, 모델 공통).

좌표: GT 좌표(mm). 저장된 점(data/points/v1)은 GT 교합 위치에 있으므로, 예측 자세는 'GT에서 상악을 얼마나 옮겼나'인
강체 변환 A로 나타냅니다(정답은 A = I). 모델 출력 T(src 입력 → ref 입력)와는 A = N_ref⁻¹ · T · N_src 관계입니다
(pred_to_world / world_to_pred).

목표 함수 (상악 점 x_i, 가장 가까운 하악 점 l_j와 법선 n_j, r_i = (A x_i - l_j)·n_j, +는 하악 바깥):
  E(A) = (1/N) Σ_{i: |A x_i - l_j| < band} ρ(r_i - gap)  +  λ_t |Δt|² + λ_r |Δθ|²      (N: 상악 점 수)
  ρ(r) = w_pen · r²                (r < 0, 뚫고 들어감: 밀어냄)
         r²                        (r ≥ 0, pull='l2': band 안의 모든 점을 표면까지 당김)
         σ² (1 - exp(-r²/σ²))      (r ≥ 0, pull='welsch': 이미 σ 정도로 가까운 점만 당김 = 맞닿는 면적 최대화)
  sigma0를 주면 σ를 sigma0에서 sigma로 반복마다 줄입니다(멀리서 출발해도 끌려오게).
  GT 교합은 맞닿은 점이 적고(2 mm 안 점의 몇 %) 나머지는 틈이 있어서, 'l2'는 GT에서도 턱을 더 꽉 물립니다.
  Δt, Δθ: 출발 자세 A0에서 상악 중심 이동(mm)과 회전(rad). 출발점에서 너무 멀어지지 않게 합니다.
풀이: 매 반복 대응점을 다시 찾고 point-to-plane Gauss-Newton 한 걸음(회전은 상악 중심 기준). 학습 없이 세트마다 계산만 합니다.
점 표본(턱당 8,192점, 간격 약 1 mm) 기반 근사이므로 0.1 mm 단위 접촉은 정확하지 않습니다.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

DEFAULTS = dict(pull='welsch', sigma=0.3, sigma0=None, band=2.0, gap=0.0, w_pen=10.0, lam_t=0.002, lam_r=2.0,
                iters=30, damping=1e-6, tol=1e-4)


def _sigma(p, it):
    if not p['sigma0']:
        return p['sigma']
    f = it / max(p['iters'] - 1, 1)
    return p['sigma0'] * (p['sigma'] / p['sigma0']) ** f


def _rho_w(r, p, sigma):
    """점별 손실 ρ와 IRLS 가중치 w (r: gap을 뺀 부호 거리)."""
    pen = r < 0
    if p['pull'] == 'l2':
        rho_out, w_out = r ** 2, np.ones_like(r)
    else:
        e = np.exp(-(r / sigma) ** 2)
        rho_out, w_out = sigma ** 2 * (1 - e), e
    return np.where(pen, p['w_pen'] * r ** 2, rho_out), np.where(pen, p['w_pen'], w_out)


def apply(A, x):
    return np.asarray(x, np.float64) @ A[:3, :3].T + A[:3, 3]


def to_world(T, N_ref, N_src):
    """모델 출력 T(입력 좌표, 단위 1/scale) → GT 좌표의 상악 변환 A(mm)."""
    return np.linalg.inv(np.asarray(N_ref, np.float64)) @ np.asarray(T, np.float64) @ np.asarray(N_src, np.float64)


def to_pred(A, N_ref, N_src):
    """GT 좌표의 상악 변환 A → 모델 출력 형식 T."""
    return np.asarray(N_ref, np.float64) @ A @ np.linalg.inv(np.asarray(N_src, np.float64))


def signed(tree, lp, ln, q):
    d, j = tree.query(q)
    return d, ((q - lp[j]) * ln[j]).sum(1), j


def occlusion_stats(up, lp, ln, A=np.eye(4), tree=None, near=2.0):
    """상악 점 → 하악 접평면 부호 거리 통계 (mm). GT(A=I) 교합 상태를 재거나 맞춤 전후를 비교할 때 씁니다."""
    tree = tree or cKDTree(lp)
    d, s, _ = signed(tree, lp, ln, apply(A, up))
    m = d < near
    sn = s[m] if m.any() else np.array([np.nan])
    return {'near_frac': float(m.mean()), 'contact_frac': float((m & (np.abs(s) < 0.3)).mean()),
            'pen03_frac': float((m & (s < -0.3)).mean()), 'pen05_frac': float((m & (s < -0.5)).mean()),
            's_p01': float(np.percentile(sn, 1)), 's_p05': float(np.percentile(sn, 5)), 's_p50': float(np.median(sn))}


def energy(up, lp, ln, A, A0, tree, p, c0, sigma=None):
    d, s, _ = signed(tree, lp, ln, apply(A, up))
    m = d < p['band']
    rho, _ = _rho_w(s[m] - p['gap'], p, sigma or p['sigma'])
    dt = apply(A, c0[None])[0] - apply(A0, c0[None])[0]
    dth = Rotation.from_matrix(A[:3, :3] @ A0[:3, :3].T).as_rotvec()
    return float(rho.sum() / len(up)) + p['lam_t'] * dt @ dt + p['lam_r'] * dth @ dth, int(m.sum())


def refine(up, lp, ln, A0, tree=None, **kw):
    """출발 자세 A0(GT 좌표, 상악 변환)에서 목표 함수를 줄인 A를 돌려줍니다. 반환: A, 정보 dict."""
    p = {**DEFAULTS, **kw}
    tree = tree or cKDTree(lp)
    up = np.asarray(up, np.float64)
    c0 = up.mean(0)
    A0 = np.asarray(A0, np.float64)
    A = A0.copy()
    e0, n0 = energy(up, lp, ln, A, A0, tree, p, c0)
    it = 0
    for it in range(p['iters']):
        q = apply(A, up)
        d, s, j = signed(tree, lp, ln, q)
        m = d < p['band']
        if m.sum() < 6:
            break
        c = apply(A, c0[None])[0]
        n = ln[j[m]]
        r = s[m] - p['gap']
        w = _rho_w(r, p, _sigma(p, it))[1] / len(up)
        J = np.hstack([np.cross(q[m] - c, n), n])                 # dr/d[ω, τ] (회전은 현재 상악 중심 기준)
        H = (J * w[:, None]).T @ J
        g = (J * w[:, None]).T @ r
        # 출발점 유지 항: 현재까지의 회전·이동 변화(선형 근사)
        dth = Rotation.from_matrix(A[:3, :3] @ A0[:3, :3].T).as_rotvec()
        dt = c - apply(A0, c0[None])[0]
        H[:3, :3] += p['lam_r'] * np.eye(3)
        H[3:, 3:] += p['lam_t'] * np.eye(3)
        g[:3] += p['lam_r'] * dth
        g[3:] += p['lam_t'] * dt
        H += p['damping'] * np.eye(6)
        x = -np.linalg.solve(H, g)
        Rinc = Rotation.from_rotvec(x[:3]).as_matrix()
        step = np.eye(4)
        step[:3, :3] = Rinc
        step[:3, 3] = c + x[3:] - Rinc @ c
        A = step @ A
        if np.linalg.norm(x[:3]) * 30 + np.linalg.norm(x[3:]) < p['tol']:
            break
    e1, n1 = energy(up, lp, ln, A, A0, tree, p, c0)
    return A, {'iters': it + 1, 'energy0': e0, 'energy1': e1, 'n_near0': n0, 'n_near1': n1}


def rmse_to_gt(up, A):
    """GT 좌표에서 상악 점을 A로 옮겼을 때 GT 위치와의 RMSE(mm)."""
    d = apply(A, up) - np.asarray(up, np.float64)
    return float(np.sqrt((d ** 2).sum(1).mean()))


def random_offset(rng, c, max_deg, max_mm):
    """상악 중심 c 기준 무작위 회전(0~max_deg°)과 이동(0~max_mm)."""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    R = Rotation.from_rotvec(axis * np.deg2rad(rng.uniform(0, max_deg))).as_matrix()
    t = rng.normal(size=3)
    t *= rng.uniform(0, max_mm) / np.linalg.norm(t)
    A = np.eye(4)
    A[:3, :3] = R
    A[:3, 3] = c + t - R @ c
    return A
