"""T-019 E005·E007: 같은 시작 자세로 돌린 두 장치(예: MPS vs CPU) 결과를 세트별로 비교.

  python GARF/torchscript/macos/compare_dev.py --dir <결과 폴더> --a mac_mps --b mac_cpu [--rec]
- CSV(<tag>_<variant>.csv)의 p00~p15(입력 단위 행렬)로 최종 자세 회전·이동(mm) 차이와 RMSE 차이를 낸다.
- --rec: <tag>_rec/*.npz로 정규화 좌표, 인코더 특징, 단계별 입력 자세·예측 차이도 낸다.
결과는 <dir>/cmp_<a>_vs_<b>.csv, _summary.json.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

SCALE_MM = 50.0


def rot_deg(Ra, Rb):
    M = Ra @ Rb.T
    s = 0.5 * np.linalg.norm([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
    return float(np.degrees(np.arctan2(s, (np.trace(M) - 1) / 2)))


def mat(row):
    return np.array([row[f'p{k:02d}'] for k in range(16)], np.float64).reshape(4, 4)


def stats(x):
    x = np.asarray(x, np.float64)
    return {'median': float(np.median(x)), 'p95': float(np.quantile(x, 0.95)), 'max': float(x.max()), 'n': int(len(x))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--variants', default='full,cut')
    ap.add_argument('--rec', action='store_true')
    a = ap.parse_args()
    rows = []
    for v in a.variants.split(','):
        A = pd.read_csv(os.path.join(a.dir, f'{a.a}_{v}.csv'), encoding='utf-8-sig').set_index('set')
        B = pd.read_csv(os.path.join(a.dir, f'{a.b}_{v}.csv'), encoding='utf-8-sig').set_index('set')
        assert list(A.index) == list(B.index), '세트 목록이 다름'
        for s in A.index:
            ra, rb = A.loc[s], B.loc[s]
            Ta, Tb = mat(ra), mat(rb)
            r = {'set': s, 'variant': v, 'rot_deg': rot_deg(Ta[:3, :3], Tb[:3, :3]),
                 'trans_mm': float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) * SCALE_MM),
                 'rmse_a': ra['rmse_mm'], 'rmse_b': rb['rmse_mm'], 'd_rmse': ra['rmse_mm'] - rb['rmse_mm'],
                 'flip_a': bool(ra['rot_err_deg'] > 90), 'flip_b': bool(rb['rot_err_deg'] > 90)}
            if a.rec:
                za = np.load(os.path.join(a.dir, f'{a.a}_rec', f'{s}_{v}.npz'))
                zb = np.load(os.path.join(a.dir, f'{a.b}_rec', f'{s}_{v}.npz'))
                assert np.array_equal(za['init'], zb['init']), f'시작 자세 다름 {s} {v}'
                r['xyz_max'] = float(np.abs(za['xyz'] - zb['xyz']).max())
                r['centers_max_mm'] = float(np.abs(za['centers'] - zb['centers']).max())
                r['latent_rel_mae'] = float(np.abs(za['latent'] - zb['latent']).mean() / np.abs(zb['latent']).mean())
                r['latent_max'] = float(np.abs(za['latent'] - zb['latent']).max())
                r['traj_max'] = float(np.abs(za['poses'] - zb['poses']).max())
                r['pred_max'] = float(np.abs(za['preds'] - zb['preds']).max())
                step = np.abs(za['poses'] - zb['poses']).reshape(za['poses'].shape[0], -1).max(1)
                r['traj_step_argmax'] = int(step.argmax())
            rows.append(r)
    df = pd.DataFrame(rows)
    tag = f'cmp_{a.a}_vs_{a.b}'
    df.to_csv(os.path.join(a.dir, tag + '.csv'), index=False, encoding='utf-8-sig')
    out = {}
    for v, g in df.groupby('variant'):
        ma, mb = g['rmse_a'].median(), g['rmse_b'].median()
        s = {'n': int(len(g)), 'rot_deg': stats(g['rot_deg']), 'trans_mm': stats(g['trans_mm']),
             'abs_d_rmse': stats(g['d_rmse'].abs()), 'median_rmse_a': float(ma), 'median_rmse_b': float(mb),
             'median_change_mm': float(ma - mb), 'n_worse_0p5': int((g['d_rmse'] >= 0.5).sum()),
             'n_better_0p5': int((g['d_rmse'] <= -0.5).sum()),
             'new_gt5': int(((g['rmse_a'] > 5) & ~(g['rmse_b'] > 5)).sum()),
             'gone_gt5': int((~(g['rmse_a'] > 5) & (g['rmse_b'] > 5)).sum()),
             'new_flip': int((g['flip_a'] & ~g['flip_b']).sum()),
             'nan_a': int(g['rmse_a'].isna().sum()), 'nan_b': int(g['rmse_b'].isna().sum()),
             'top_rot': g.nlargest(3, 'rot_deg')[['set', 'rot_deg', 'trans_mm', 'd_rmse']].to_dict('records')}
        if a.rec:
            for k in ('xyz_max', 'centers_max_mm', 'latent_rel_mae', 'latent_max', 'traj_max', 'pred_max'):
                s[k] = stats(g[k])
        out[v] = s
        print(v, json.dumps({k: x for k, x in s.items() if k != 'top_rot'}, ensure_ascii=False))
        print('  상위 회전 차이', s['top_rot'])
    json.dump(out, open(os.path.join(a.dir, tag + '_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
