"""base 컷 숫자 계산 (sap 환경). 파일럿 ②번(평면 + 치아 범위 상자)을 세트 목록에 적용.

입력: 디코딩 캐시(npz), 정렬 행렬 CSV(align_sample.py 출력), 치아 분할(teeth_seg.py 출력)
출력: params CSV (base_cut_apply.py가 읽는 형식, 원본 좌표 기준), qc CSV

계산은 정렬 좌표에서 합니다(교합평면 법선이 크게 틀어지면 +Y로 대체하는 보정 때문).
저장할 때 p0·n·e1을 원본 좌표로 되돌립니다. 회전·이동은 거리를 바꾸지 않으므로 d와 상자 값은 그대로입니다.
저장값을 base_cut_apply.cut_mask로 원본 좌표에서 다시 계산해, 정렬 좌표 결과와 같은지 확인합니다(mismatch 열).

보완 (2026-12-11):
- 방향 불일치: 원본 방향 판정(orientation_flipped)과 정렬 결과의 위아래가 어긋나면(flip_mismatch)
  정렬 행렬에 X축 180° 회전을 곱해 보정한 뒤 계산. 보정 후에도 위아래가 뒤집히면(upside_down) 자르지 않음(method NONE).
- 교합 어긋남: 상하악이 서로 1mm 넘게 파고든 정점 수(bite_pen_n)와 1분위 부호 거리(bite_pen_p01).
  정상 교합은 거의 0. bite_pen_n >= 1000 이고 bite_pen_p01 < -2mm 이면 bite_misaligned (제외 후보).

실행:
    /home/hbcho/miniconda3/envs/sap/bin/python -I base_cut_params.py --sets-csv X --transforms Y --cache-dir Z --out-params P --out-qc Q
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_cut_apply import cut_mask  # noqa: E402
from base_cut_box import plane_axes  # noqa: E402
from base_cut_pilot import MC, occlusal_plane  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

TOOTH_MAX, MARGIN, PAD, D_FALLBACK = 15.0, 3.0, 10.0, 13.0
PEN_STEP, PEN_DEPTH, PEN_N, PEN_P01 = 3, 1.0, 1000, -2.0  # 교합 어긋남 지표
FLIP_X = np.diag([1.0, -1.0, -1.0, 1.0])  # X축 기준 180° 회전 (위아래 뒤집기)


def vertex_normals(v, f):
    t = v[f]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def penetration(va, vb, nb, tb):
    """va 정점(PEN_STEP개마다 하나)이 vb 표면 안쪽으로 파고든 정도. 반환: (PEN_DEPTH mm 넘게 파고든 정점 수 추정, 1분위 부호 거리)"""
    q = va[::PEN_STEP]
    d, i = tb.query(q, distance_upper_bound=10)
    ok = np.isfinite(d)
    if not ok.any():
        return 0, np.nan
    sd = np.einsum('ij,ij->i', q[ok] - vb[i[ok]], nb[i[ok]])
    return int((sd < -PEN_DEPTH).sum() * PEN_STEP), float(np.percentile(sd, 1))


def one(args):
    s, M, status, flipped, cache_dir = args
    prm = {'set': s}
    qc = {'set': s, 'align_status': status}
    try:
        z = np.load(os.path.join(cache_dir, s + '.npz'))
        sg = np.load(os.path.join(cache_dir, 'seg', s + '.npz'))
        files = json.load(open(os.path.join(cache_dir, s + '.files.json'), encoding='utf-8'))
        if json.loads(str(sg['files'])) != files:
            raise RuntimeError('seg 캐시 파일명 불일치')
        if M is None:  # 정렬 실패 → 원본 좌표 그대로 (수평면 대체는 의미 없음)
            M = np.eye(4)
            qc['align_status'] = 'error(원본 좌표 사용)'
        # 원본 방향 판정(orientation_flipped)과 정렬 결과의 위아래가 어긋나면 정렬 행렬이 틀린 것으로 보고 180° 보정
        align_flips = M[1, 1] < 0  # 원본 +Y가 정렬 후 아래를 향함
        qc['flip_mismatch'] = bool(align_flips != flipped)
        if qc['flip_mismatch']:
            M = FLIP_X @ M
        R, t = M[:3, :3], M[:3, 3]
        qc['det'] = round(float(np.linalg.det(R)), 4)
        V = {p: z[p + '_v'].astype(np.float64) @ R.T + t for p in ('upper', 'lower')}
        p0, n, band, npts, tilt = occlusal_plane(V['upper'], V['lower'])
        e1, e2 = plane_axes(n)
        qc.update(contact_band=band, contact_pts=npts, pca_tilt_deg=round(tilt, 1),
                  normal_fallback=bool(n[0] == 0 and n[2] == 0), upside_down=bool(n[1] < 0))
        raw = {'p0': R.T @ (p0 - t), 'n': R.T @ n, 'e1': R.T @ e1}
        for k, vec in raw.items():
            for c, val in zip('xyz', vec):
                prm['%s_%s' % (k, c)] = float(val)
        for pose, side in (('upper', 1), ('lower', -1)):
            v = V[pose]
            q = v - p0
            h = q @ n
            tooth = (sg[pose + '_fdi'] > 0) & (side * h < TOOTH_MAX)
            ok = tooth.sum() >= 200 and not qc['upside_down']
            if ok:
                x, zz = q[tooth] @ e1, q[tooth] @ e2
                d = float(np.percentile(side * h[tooth], 99)) + MARGIN
                box = dict(x_min=float(np.percentile(x, 1)) - PAD, x_max=float(np.percentile(x, 99)) + PAD,
                           z_min=float(np.percentile(zz, 1)) - PAD, z_max=float(np.percentile(zz, 99)) + PAD)
            else:
                d, box = D_FALLBACK, dict(x_min=np.nan, x_max=np.nan, z_min=np.nan, z_max=np.nan)
            if qc['upside_down']:  # 보정 후에도 위아래가 뒤집힌 세트는 컷 기준을 믿을 수 없어 자르지 않음
                d = 1e6
            prm[pose + '_method'] = 'B1' if ok else ('NONE' if qc['upside_down'] else 'A13')
            prm[pose + '_d'] = round(d, 3)
            for k, val in box.items():
                prm['%s_%s' % (pose, k)] = round(val, 3) if np.isfinite(val) else np.nan
            # 저장값으로 원본 좌표에서 다시 계산 (로더와 같은 함수)
            keep = cut_mask(z[pose + '_v'].astype(np.float64), prm, pose)
            keep_al = side * h < prm[pose + '_d']
            if ok:
                xa, za = q @ e1, q @ e2
                keep_al &= (xa > prm[pose + '_x_min']) & (xa < prm[pose + '_x_max']) & \
                           (za > prm[pose + '_z_min']) & (za < prm[pose + '_z_max'])
            all_tooth = sg[pose + '_fdi'] > 0
            qc[pose + '_seg_ok'] = ok
            qc[pose + '_tooth_frac'] = round(float(all_tooth.mean()), 3)
            qc[pose + '_keep'] = round(float(keep.mean()), 3)
            qc[pose + '_tooth_cut'] = round(float((~keep[tooth]).mean()), 4) if ok else np.nan
            qc[pose + '_mismatch'] = int((keep != keep_al).sum())
            qc[pose + '_nv'] = len(keep)
        # 교합 어긋남: 원본에서 상하악이 맞물려 있지 않으면 서로 파고듦 (정상 교합은 거의 0)
        F = {p: z[p + '_f'].astype(np.int64) for p in ('upper', 'lower')}
        Nn = {p: vertex_normals(V[p], F[p]) for p in ('upper', 'lower')}
        Tr = {p: cKDTree(V[p]) for p in ('upper', 'lower')}
        pu, qu = penetration(V['upper'], V['lower'], Nn['lower'], Tr['lower'])
        pl, ql = penetration(V['lower'], V['upper'], Nn['upper'], Tr['upper'])
        qc['bite_pen_n'] = pu + pl
        qc['bite_pen_p01'] = round(float(np.nanmin([qu, ql])), 2) if np.isfinite([qu, ql]).any() else np.nan
        qc['bite_misaligned'] = bool(qc['bite_pen_n'] >= PEN_N and qc['bite_pen_p01'] < PEN_P01)
        prm['upper_file'], prm['lower_file'] = files['upper'], files['lower']
        qc['error'] = ''
    except Exception as ex:
        qc['error'] = repr(ex)[:300]
    return prm, qc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets-csv', required=True)
    ap.add_argument('--transforms', required=True)
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--out-params', required=True)
    ap.add_argument('--out-qc', required=True)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    sets = pd.read_csv(a.sets_csv, encoding='utf-8-sig')['set'].tolist()
    T = pd.read_csv(a.transforms, encoding='utf-8-sig').set_index('set')
    O = pd.read_csv(a.sets_csv, encoding='utf-8-sig').set_index('set')['orientation_flipped'].astype(str) == 'True'
    jobs = []
    for s in sets:
        st = T.loc[s, 'status'] if s in T.index else 'missing'
        M = T.loc[s, MC].to_numpy(float).reshape(4, 4) if st in ('ok', '확인 필요') else None
        jobs.append((s, M, st, bool(O[s]), a.cache_dir))
    with Pool(a.workers) as p:
        res = p.map(one, jobs)
    pd.DataFrame([r for r, _ in res]).to_csv(a.out_params, index=False, encoding='utf-8-sig')
    pd.DataFrame([q for _, q in res]).to_csv(a.out_qc, index=False, encoding='utf-8-sig')
    Q = pd.DataFrame([q for _, q in res])
    print('params %d세트, 오류 %d' % (len(Q), (Q['error'] != '').sum()), flush=True)


if __name__ == '__main__':
    main()
