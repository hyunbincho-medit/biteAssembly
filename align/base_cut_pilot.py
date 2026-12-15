"""base 제거 파일럿 - A. 평면 컷 (sap 환경)

정렬 좌표(M_lower 적용)에서:
  1. 상하악이 맞닿는 정점(서로 band mm 이내)으로 교합평면(p0, n)을 맞춤. n은 하악→상악 방향.
  2. 하악은 h = (v-p0)·n > -d, 상악은 h < +d 인 정점만 남김. (d mm보다 먼 쪽 = base)
메쉬는 저장하지 않고, 세트별 평면 값만 CSV로 남깁니다(같은 평면을 상하악 모두에 쓰므로 GT 관계 불변).
렌더: 남는 부분은 색, 잘리는 부분은 회색. d 값별로 정면·측면.

실행:
    /home/hbcho/miniconda3/envs/sap/bin/python base_cut_pilot.py
"""
import argparse
import os
import struct
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
CACHE = os.path.join(HERE, 'cache')
W, H = 360, 280
BG = np.array([27, 28, 32], np.uint8)
BLUE, RED, GREY = np.array([47, 127, 208]), np.array([216, 64, 64]), np.array([95, 95, 95])
MC = ['lower_m%d%d' % (i, j) for i in range(4) for j in range(4)]


def vnormals(v, f):
    t = v[f]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); n = np.zeros_like(v)
    for c in range(3):
        for k in range(3):
            n[:, c] += np.bincount(f[:, k], weights=fn[:, c], minlength=len(v))
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def png(path, img):
    h, w, _ = img.shape
    raw = b''.join(b'\x00' + img[y].tobytes() for y in range(h))
    ch = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    open(path, 'wb').write(b'\x89PNG\r\n\x1a\n' + ch(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                           + ch(b'IDAT', zlib.compress(raw, 6)) + ch(b'IEND', b''))


def render(meshes, d, up, box):
    """meshes: [(v, n, colors(N,3), edge_len)]; 카메라는 +d 쪽에서 -d 방향을 봄. box: 화면 맞춤용 정점."""
    f = d / np.linalg.norm(d); r = np.cross(up, f); r /= np.linalg.norm(r); u = np.cross(f, r)
    P = box @ np.stack([r, u]).T
    lo, hi = P.min(0), P.max(0); span = max((hi - lo)[0] / (W * .94), (hi - lo)[1] / (H * .94), 1e-6); pc = (lo + hi) / 2
    pix, dep, col = [], [], []
    for v, n, c, el in meshes:
        x = (v @ r - pc[0]) / span + W / 2; y = H / 2 - (v @ u - pc[1]) / span; z = v @ f
        cl = (c * (0.25 + 0.75 * np.abs(n @ f))[:, None]).clip(0, 255).astype(np.uint8)
        s = int(np.clip(np.ceil(el / span * 1.4), 1, 5))
        for dx in range(s):
            for dy in range(s):
                xi = (x + dx - s / 2).astype(np.int64); yi = (y + dy - s / 2).astype(np.int64)
                ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
                pix.append(yi[ok] * W + xi[ok]); dep.append(z[ok]); col.append(cl[ok])
    pix = np.concatenate(pix); dep = np.concatenate(dep); col = np.concatenate(col)
    o = np.lexsort((-dep, pix)); pix, col = pix[o], col[o]; first = np.r_[True, pix[1:] != pix[:-1]]
    img = np.tile(BG, (H * W, 1)); img[pix[first]] = col[first]
    return img.reshape(H, W, 3)


def occlusal_plane(U, L):
    """맞닿는 정점으로 평면 추정. 접촉이 적으면 band를 넓힘."""
    tu, tl = cKDTree(U), cKDTree(L)
    for band in (1.5, 3.0, 5.0, 8.0):
        du, _ = tl.query(U, distance_upper_bound=band); dl, _ = tu.query(L, distance_upper_bound=band)
        pts = np.concatenate([U[np.isfinite(du)], L[np.isfinite(dl)]])
        if len(pts) >= 300:
            break
    p0 = pts.mean(0)
    w, V = np.linalg.eigh(np.cov((pts - p0).T)); n = V[:, 0]
    if n @ (U.mean(0) - L.mean(0)) < 0:
        n = -n
    # 접촉점이 한 줄로 몰리면 PCA 법선이 틀어짐. 정렬 좌표에서는 교합평면 법선 ≈ +Y 이므로
    # 20°보다 많이 벗어나면 +Y를 사용.
    # 정렬이 위아래로 뒤집혀 상악이 아래에 있는 세트도 있으므로(n ≈ -Y) Y축과의 각도는 부호 없이 재고,
    # 대체할 때도 상하악 방향(n의 Y 부호)을 유지. (기록용 tilt는 +Y 기준 그대로: 90° 초과면 뒤집힘)
    tilt = float(np.degrees(np.arccos(np.clip(n[1], -1, 1))))
    tilt_axis = float(np.degrees(np.arccos(np.clip(abs(n[1]), 0, 1))))
    if tilt_axis > 20:
        n = np.array([0.0, 1.0 if n[1] >= 0 else -1.0, 0.0])
    return p0, n, band, len(pts), tilt


def one(args):
    s, M, ds, out_dir = args
    z = np.load(os.path.join(CACHE, s + '.npz'))
    R, t = M[:3, :3], M[:3, 3]
    U = z['upper_v'].astype(np.float64) @ R.T + t; Uf = z['upper_f'].astype(np.int64)
    L = z['lower_v'].astype(np.float64) @ R.T + t; Lf = z['lower_f'].astype(np.int64)
    p0, n, band, npts, tilt = occlusal_plane(U, L)
    hu, hl = (U - p0) @ n, (L - p0) @ n
    nu, nl = vnormals(U, Uf), vnormals(L, Lf)
    eu = np.linalg.norm(U[Uf[:, 0]] - U[Uf[:, 1]], axis=1).mean(); el = np.linalg.norm(L[Lf[:, 0]] - L[Lf[:, 1]], axis=1).mean()
    box = np.concatenate([U[::20], L[::20]])
    rows, panels = [], []
    for d in ds:
        ku, kl = hu < d, hl > -d
        cu = np.where(ku[:, None], BLUE, GREY).astype(float); cl = np.where(kl[:, None], RED, GREY).astype(float)
        ms = [(U, nu, cu, eu), (L, nl, cl, el)]
        panels += [render(ms, np.array([0, 0.15, 1.0]), np.array([0, 1.0, 0]), box),
                   render(ms, np.array([1.0, 0.15, 0.2]), np.array([0, 1.0, 0]), box)]
        rows.append(dict(set=s, d=d, keep_upper=ku.mean(), keep_lower=kl.mean()))
    sep = np.tile(np.array([120, 120, 120], np.uint8), (H, 3, 1))
    img = panels[0]
    for p in panels[1:]:
        img = np.concatenate([img, sep, p], 1)
    png(os.path.join(out_dir, s[:8] + '.png'), img)
    plane = dict(set=s, p0_x=p0[0], p0_y=p0[1], p0_z=p0[2], n_x=n[0], n_y=n[1], n_z=n[2], contact_band=band, contact_pts=npts, pca_tilt_deg=tilt, normal_fallback=tilt > 20,
                 upper_h_max=np.percentile(hu, 99.5), lower_h_min=np.percentile(hl, 0.5))
    return plane, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--transforms', default=os.path.join(BASE, 'docs', 'eda_out', 'align_sample', 'align_transforms.csv'))
    ap.add_argument('--out-dir', default=os.path.join(BASE, 'docs', 'eda_out', 'base_cut_pilot'))
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--d', type=float, nargs='+', default=[10.0, 13.0])
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out_dir, 'plane'), exist_ok=True)
    T = pd.read_csv(a.transforms, encoding='utf-8-sig')
    T['partial'] = T.partial_lower | T.partial_upper
    # 표본 선택: 방향 뒤집힘 2, partial 6, full 12 (높이가 큰 = base가 큰 세트 우선)
    S = pd.read_csv(os.path.join(BASE, 'data', 'eda_out', 'clean_all', 'set_summary.csv'), encoding='utf-8-sig')[['set', 'upper_ext_y', 'lower_ext_y']]
    T = T.merge(S, on='set'); T['ext'] = T[['upper_ext_y', 'lower_ext_y']].max(1)
    flip = T[T.orientation_flipped].head(2)
    rest = T[~T.set.isin(flip.set)]
    part = rest[rest.partial].sort_values('ext', ascending=False).iloc[::4].head(6)
    full = rest[~rest.partial].sort_values('ext', ascending=False).iloc[::3].head(a.n - 8)
    pick = pd.concat([flip, part, full])
    jobs = [(r['set'], r[MC].to_numpy(float).reshape(4, 4), a.d, os.path.join(a.out_dir, 'plane')) for _, r in pick.iterrows()]
    with Pool(8) as p:
        res = p.map(one, jobs)
    planes = pd.DataFrame([r[0] for r in res]); keeps = pd.DataFrame([x for r in res for x in r[1]])
    planes = planes.merge(pick[['set', 'partial', 'orientation_flipped', 'ext']], on='set')
    planes.to_csv(os.path.join(a.out_dir, 'plane_cut_params.csv'), index=False, encoding='utf-8-sig')
    keeps.to_csv(os.path.join(a.out_dir, 'plane_cut_keep.csv'), index=False, encoding='utf-8-sig')
    print(planes[['set', 'partial', 'orientation_flipped', 'ext', 'pca_tilt_deg', 'normal_fallback', 'upper_h_max', 'lower_h_min']].round(1).to_string())
    print(keeps.pivot(index='set', columns='d', values=['keep_upper', 'keep_lower']).round(2).to_string())


if __name__ == '__main__':
    main()
