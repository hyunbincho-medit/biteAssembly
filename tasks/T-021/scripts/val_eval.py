"""T-021 E003/E008 evaluation in the research environment (WSL, pandas). test is never used.

  python tasks/T-021/scripts/val_eval.py desktop/build/t021/e008/val_cuda.npz --out desktop/build/t021/e008 [--reference-refine]

Compares, on the same val inputs (pose_rng(set, 0), 2,500 points, OSI+20, K=1):
  t018    T-018 E006 ts_cuda predictions (GARF/runs/torchscript/t015_e006/e006_val/ts_cuda_*.csv)
  ts      Desktop v1.2.0 TorchScript engine (val_infer.py)
  refined Desktop refinement (w07_a15_lp) of ts
  ref_refined  research reference bitedata.refine (w07_a15_lp) of the same ts (--reference-refine)
  legacy  Desktop v1.1.1 engine (bite_garf_pub last.ckpt), when present
Metrics: bitedata.metrics.evaluate_pair on the stored 8,192 points in the input pose.
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
from bitedata import SCALE_MM  # noqa: E402
from bitedata import refine as rf  # noqa: E402
from bitedata.metrics import evaluate_pair  # noqa: E402
from bitedata.poses import pose_rng, sample_pair, stored_in_pose  # noqa: E402

POINTS = os.path.join(REPO, 'GARF', 'runs', 'torchscript', 'points_v1_local')
T018 = os.path.join(REPO, 'GARF', 'runs', 'torchscript', 't015_e006', 'e006_val')
W07 = {'sigma': 0.7, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.001, 'lam_r': 1.0}
G = {}


def t018_matrices(variant):
    df = pd.read_csv(os.path.join(T018, f'ts_cuda_{variant}.csv'), encoding='utf-8-sig').set_index('set')
    return {s: df.loc[s, [f'p{k:02d}' for k in range(16)]].to_numpy(np.float64).reshape(4, 4) for s in df.index}


def pose_diff(a, b, src):
    """Rotation (deg), translation (mm) and point RMSE (mm) between two input-frame predictions."""
    deg = float(np.rad2deg(Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).magnitude()))
    mm = float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * SCALE_MM)
    d = src @ (a - b)[:3, :3].T + (a - b)[:3, 3]
    return deg, mm, float(np.sqrt((d ** 2).sum(1).mean()) * SCALE_MM)


def job(item):
    name, variant, mats = item
    z = np.load(os.path.join(POINTS, name + '.npz'))
    pair = sample_pair(z, pose_rng(name, 0), 2500, cut_prob=1.0 if variant == 'cut' else 0.0)
    ev = stored_in_pose(z, pair, SCALE_MM)
    if G['reference_refine'] and np.isfinite(mats['ts']).all():
        up, lp, ln = (np.asarray(z[f'{j}_{variant}_{k}'], np.float64) for j, k in (('upper', 'p'), ('lower', 'p'), ('lower', 'n')))
        ln = ln / np.linalg.norm(ln, axis=1, keepdims=True)
        a0 = rf.to_world(mats['ts'], pair['N_ref'], pair['N_src'])
        a, info = rf.refine(up, lp, ln, a0, tree=cKDTree(lp), **W07)
        mats['ref_refined'] = rf.to_pred(a, pair['N_ref'], pair['N_src'])
    rows = []
    for method, t in mats.items():
        row = {'set': name, 'variant': variant, 'method': method}
        if t is not None and np.isfinite(t).all():
            row.update(evaluate_pair(ev, t, SCALE_MM))
            r = t[:3, :3]
            row['det'] = float(np.linalg.det(r))
            row['orth_err'] = float(np.abs(r @ r.T - np.eye(3)).max())
        else:
            row['rmse_mm'] = np.nan
        rows.append(row)
    diffs = {}
    for a, b in (('ts', 't018'), ('refined', 'ref_refined'), ('ts', 'legacy')):
        if mats.get(a) is not None and mats.get(b) is not None:
            diffs[f'{a}_vs_{b}'] = pose_diff(mats[a], mats[b], ev['src_points'])
    return rows, {'set': name, 'variant': variant, **{f'{k}_{q}': v[i] for k, v in diffs.items()
                                                      for i, q in enumerate(('deg', 'mm', 'rmse'))}}


def summary(d):
    ok = d[d['rmse_mm'].notna()]
    r = ok['rmse_mm']
    return {'n': len(d), 'nan': int(len(d) - len(ok)), 'median': r.median(), 'mean': r.mean(), 'p90': r.quantile(0.9),
            'p95': r.quantile(0.95), 'lt1': (r < 1).mean(), 'lt2': (r < 2).mean(), 'gt5': int((r > 5).sum()),
            'flip': int((ok['rot_err_deg'] > 90).sum()), 'rot_median': ok['rot_err_deg'].median(),
            'trans_median': ok['trans_err_mm'].median(), 'pen_frac_median': ok['pred_pen_frac'].median(),
            'contact_frac_median': ok['pred_contact_frac'].median(), 'signed_p01_median': ok['pred_signed_p01'].median(),
            'det_min': ok['det'].min(), 'orth_err_max': ok['orth_err'].max()}


def paired(rows, a, b):
    x = rows[rows.method == a].set_index('set')['rmse_mm']
    y = rows[rows.method == b].set_index('set')['rmse_mm']
    d = (x - y).dropna()
    return {'pair': f'{a}-{b}', 'n': len(d), 'median_diff': float(x.median() - y.median()), 'abs_diff_median': float(d.abs().median()),
            'abs_diff_p95': float(d.abs().quantile(0.95)), 'worse_0.5': int((d > 0.5).sum()), 'better_0.5': int((d < -0.5).sum()),
            'new_gt5': int(((x > 5) & (y <= 5)).sum()), 'gone_gt5': int(((x <= 5) & (y > 5)).sum()),
            'new_flip': int(((rows[rows.method == a].set_index('set')['rot_err_deg'] > 90)
                             & (rows[rows.method == b].set_index('set')['rot_err_deg'] <= 90)).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('npz')
    ap.add_argument('--out', required=True)
    ap.add_argument('--reference-refine', action='store_true')
    ap.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()
    G['reference_refine'] = a.reference_refine
    src = np.load(a.npz, allow_pickle=True)  # local output of val_infer.py
    names = [str(n) for n in src['names']]
    variants = sorted({k.split('_')[0] for k in src.files if k.endswith('_ts')}, key=['full', 'cut'].index)
    items = []
    for variant in variants:
        t018 = t018_matrices(variant)
        for i, name in enumerate(names):
            mats = {'t018': t018[name], 'ts': src[f'{variant}_ts'][i]}
            for k in ('refined', 'legacy'):
                if f'{variant}_{k}' in src.files:
                    mats[k] = src[f'{variant}_{k}'][i]
            items.append((name, variant, mats))
    with Pool(a.workers) as pool:
        out = pool.map(job, items, chunksize=4)
    rows = pd.DataFrame([r for rr, _ in out for r in rr])
    diffs = pd.DataFrame([d for _, d in out])
    os.makedirs(a.out, exist_ok=True)
    tag = os.path.splitext(os.path.basename(a.npz))[0]
    rows.to_csv(os.path.join(a.out, f'{tag}_rows.csv'), index=False, encoding='utf-8-sig')
    diffs.to_csv(os.path.join(a.out, f'{tag}_diffs.csv'), index=False, encoding='utf-8-sig')
    report = {'npz': os.path.abspath(a.npz), 'device': str(src['device']), 'n_sets': len(names)}
    for variant in variants:
        r = rows[rows.variant == variant]
        report[variant] = {m: summary(r[r.method == m]) for m in r.method.unique()}
        report[variant]['paired'] = [paired(r, x, y) for x, y in (('ts', 't018'), ('refined', 'ref_refined'), ('refined', 'ts'),
                                                                  ('ts', 'legacy'), ('refined', 'legacy'))
                                     if x in set(r.method) and y in set(r.method)]
        dv = diffs[diffs.variant == variant]
        report[variant]['pose_diff'] = {c: {'median': float(dv[c].median()), 'p95': float(dv[c].quantile(0.95)), 'max': float(dv[c].max())}
                                        for c in dv.columns if c not in ('set', 'variant')}
        if {'ts', 'refined'} <= set(r.method):
            q = pd.DataFrame({'set': r[r.method == 'ts']['set'].values,
                              'before_mm': r[r.method == 'ts']['rmse_mm'].values,
                              'after_mm': r[r.method == 'refined']['rmse_mm'].values})
            q.to_csv(os.path.join(a.out, f'{tag}_{variant}_quality_input.csv'), index=False, encoding='utf-8-sig')
    for k in ('ts_sec', 'ref_sec', 'legacy_sec'):
        for variant in variants:
            if f'{variant}_{k}' in src.files:
                v = src[f'{variant}_{k}']
                report[variant][k] = {'p50': float(np.median(v)), 'p95': float(np.quantile(v, 0.95)), 'max': float(v.max()), 'first': float(v[0])}
        if f'full_ref_status' in src.files:
            report['ref_status'] = {variant: pd.Series(src[f'{variant}_ref_status']).value_counts().to_dict() for variant in variants}
    with open(os.path.join(a.out, f'{tag}_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)
    for variant in variants:
        print(variant)
        print(pd.DataFrame({m: s for m, s in report[variant].items() if m not in ('paired', 'pose_diff') and isinstance(s, dict) and 'median' in s}).T
              [['n', 'nan', 'median', 'mean', 'p95', 'lt2', 'gt5', 'flip', 'rot_median', 'pen_frac_median']].round(4).to_string())
        print(pd.DataFrame(report[variant]['paired']).round(4).to_string(index=False))
        print(pd.DataFrame(report[variant]['pose_diff']).T.round(5).to_string())


if __name__ == '__main__':
    main()
