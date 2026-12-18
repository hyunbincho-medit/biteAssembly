"""후처리 정밀 맞춤 ②: GARF가 낸 답(infer_study의 답 K개)에 refine을 적용하고, 설정과 답 고르기 방식을 비교합니다.

실행 (저장소 최상위에서, garf 환경; GARF/infer_study.py를 먼저 돌려 {config}_samples.npz가 있어야 함):
  python refine/apply_garf.py --exp_name bite_garf_pub_ft --subset val --configs osi1_s20,osi1_s50
결과: refine/runs/apply/{exp}_{subset}/
  rows.csv     세트 × 설정(config) × 후처리 설정(setting) × 답 번호(k)별 지표 (eval_bite.py와 같은 지표 + 맞물림 에너지)
  summary.csv  config × setting × 고르기(rule)별 요약 (utf-8-sig)

- 입력 자세와 지표는 eval_bite.py·infer_study.py와 같습니다(세트 이름 + pose_seed, full, 학습 설정 점 수).
  모델 답 T(입력 좌표)를 GT 좌표의 상악 변환 A로 바꿔 맞춘 뒤(refine.to_world), 다시 T로 돌려 같은 함수로 잽니다.
- 맞춤에는 저장된 full 점(턱당 8,192점)을 씁니다. 하악은 그대로 두고 상악만 움직입니다. 정답 자세는 쓰지 않습니다.
- setting 'none' = 후처리 없음 (비교 기준).
- 답 고르기 (정답 없이):
    first      첫 번째 답
    medoid{K}  처음 K개 중 다른 답들과 가장 가까운 답 (후처리 전 거리 기준)
    minE{K}    처음 K개를 모두 맞춘 뒤 맞물림 에너지(출발점 유지 항 제외)가 가장 낮은 답
  참고용 oracle{K}: 처음 K개 중 맞춘 뒤 정답에 가장 가까운 답 (정답을 알아야 하므로 실제로는 못 씀).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bitedata import POINTS_DIR, SCALE_MM, SPLIT_CSV  # noqa: E402
from bitedata import refine as rf  # noqa: E402
from bitedata.metrics import evaluate_pair, summarize  # noqa: E402
from bitedata.monitor import INPUT_KEYS  # noqa: E402
from bitedata.poses import pose_rng, sample_pair, stored_in_pose  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

GARF_RUNS = os.path.join(ROOT, 'GARF', 'runs')
SETTINGS = {
    'none': None,
    'w03': {},
    'w05': {'sigma': 0.5},
    'w03_a15': {'sigma0': 1.5, 'band': 3.0},
    'w05_a15': {'sigma': 0.5, 'sigma0': 1.5, 'band': 3.0},
    'w07_a15': {'sigma': 0.7, 'sigma0': 1.5, 'band': 3.0},
    'w10_a20': {'sigma': 1.0, 'sigma0': 2.0, 'band': 4.0},
    'w05_a20': {'sigma': 0.5, 'sigma0': 2.0, 'band': 4.0},
    'w05_a15_lp': {'sigma': 0.5, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.001, 'lam_r': 1.0},   # 출발점 유지 ½
    'w07_a15_lp': {'sigma': 0.7, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.001, 'lam_r': 1.0},
    'w05_a15_lq': {'sigma': 0.5, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.0005, 'lam_r': 0.5},  # 출발점 유지 ¼
    'w07_a15_lq': {'sigma': 0.7, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.0005, 'lam_r': 0.5},
    'w05_a15_hp': {'sigma': 0.5, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.004, 'lam_r': 4.0},   # 출발점 유지 ×2
}
DEFAULT_INPUT = {'points_dir': POINTS_DIR, 'split_csv': SPLIT_CSV, 'rot_mode': 'so3', 'max_deg': 15.0,
                 'trans_mm': 10.0, 'scale_mm': SCALE_MM, 'pose_seed': 0}            # GARF/garf_common.py와 같음
G = {}


def run(job):
    name, Ts_by_cfg = job
    inp, num_points, settings = G['inp'], G['num_points'], G['settings']
    sc = inp['scale_mm']
    z = np.load(os.path.join(inp['points_dir'], name + '.npz'))
    pair = sample_pair(z, pose_rng(name, inp['pose_seed']), num_points, cut_prob=0.0, rot_mode=inp['rot_mode'],
                       max_deg=inp['max_deg'], trans_mm=inp['trans_mm'], scale=sc)
    ev = stored_in_pose(z, pair, sc)
    up, lp, ln = (np.asarray(z[k], np.float64) for k in ('upper_full_p', 'lower_full_p', 'lower_full_n'))
    ln = ln / np.linalg.norm(ln, axis=1, keepdims=True)
    tree = cKDTree(lp)
    c0 = up.mean(0)
    rows = []
    for config, Ts in Ts_by_cfg.items():
        for k, T in enumerate(Ts):
            if not np.isfinite(T).all():
                continue
            A0 = rf.to_world(T, pair['N_ref'], pair['N_src'])
            for sname in settings:
                kw = SETTINGS[sname]
                A, info = (A0, {}) if kw is None else rf.refine(up, lp, ln, A0, tree=tree, **kw)
                p = {**rf.DEFAULTS, **(kw or {})}
                e_data = rf.energy(up, lp, ln, A, A, tree, p, c0)[0]        # A0 = A → 출발점 유지 항 0
                m = evaluate_pair(ev, rf.to_pred(A, pair['N_ref'], pair['N_src']), sc)
                rows.append({'set': name, 'config': config, 'setting': sname, 'k': k, 'e_data': e_data,
                             'iters': info.get('iters', 0), **m})
    return rows


def pick(df, D, K, rule):
    """세트마다 한 행을 고릅니다. df: 한 config·setting의 행, D: {set: 답끼리 거리[K,K]}."""
    d = df[df['k'] < K]
    if rule == 'first':
        return d[d['k'] == 0]
    if rule == 'minE':
        return d.loc[d.groupby('set')['e_data'].idxmin()]
    if rule == 'oracle':
        return d.loc[d.groupby('set')['rmse_mm'].idxmin()]
    if rule == 'medoid':
        kk = {s: int(np.argmin(D[s][:K, :K].sum(1))) for s in d['set'].unique()}
        return d[d['k'] == d['set'].map(kk)]
    raise ValueError(rule)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--subset', default='val')
    ap.add_argument('--configs', default='osi1_s20,osi1_s50')
    ap.add_argument('--settings', default=','.join(SETTINGS))
    ap.add_argument('--ks', default='5,10', help='고르기에 쓸 답 개수들')
    ap.add_argument('--n_answers', type=int, default=0, help='세트마다 처음 몇 개 답만 맞출지 (0 = 전부)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    cfg_path = os.path.join(GARF_RUNS, 'LOG', a.exp_name, 'bite_config.json')       # 없으면 infer_study와 같은 기본값
    conf = json.load(open(cfg_path, encoding='utf-8')) if os.path.exists(cfg_path) else None
    G['inp'] = {k: conf['bite'][k] for k in INPUT_KEYS} if conf else dict(DEFAULT_INPUT)
    if not os.path.isabs(G['inp']['points_dir']):
        G['inp']['points_dir'] = os.path.join(ROOT, G['inp']['points_dir'])
    G['num_points'] = conf['flags']['num_points'] if conf else 2500
    G['settings'] = a.settings.split(',')
    configs = a.configs.split(',')
    src = os.path.join(GARF_RUNS, 'eval', 'infer_study', f'{a.exp_name}_{a.subset}')
    out = a.out or os.path.join(ROOT, 'refine', 'runs', 'apply', f'{a.exp_name}_{a.subset}')
    os.makedirs(out, exist_ok=True)

    samp = {c: np.load(os.path.join(src, f'{c}_samples.npz')) for c in configs}
    names = [str(n) for n in samp[configs[0]]['names']]
    if a.limit:
        names = names[:a.limit]
    idx = {c: {str(n): i for i, n in enumerate(samp[c]['names'])} for c in configs}
    K = samp[configs[0]]['Ts'].shape[1] if not a.n_answers else min(a.n_answers, samp[configs[0]]['Ts'].shape[1])
    jobs = [(n, {c: samp[c]['Ts'][idx[c][n]][:K] for c in configs}) for n in names]
    D = {c: {n: samp[c]['D'][idx[c][n]] for n in names} for c in configs}
    errs = {c: {n: samp[c]['err'][idx[c][n]] for n in names} for c in configs}
    ks = sorted({1, *[int(k) for k in a.ks.split(',') if int(k) <= K]})
    print(f'{a.exp_name} {a.subset} {len(names)}세트, config {configs}, 답 {K}개, 후처리 {G["settings"]}, 결과 {out}',
          flush=True)

    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = [r for rr in pool.imap(run, jobs, chunksize=2) for r in rr]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'rows.csv'), index=False, encoding='utf-8-sig')
    print(f'맞춤 {len(df)}건, {time.time() - t0:.0f}s', flush=True)

    # 확인: 후처리 없음의 RMSE ≈ infer_study의 err (err는 입력 점, 여기와 eval_bite.py는 저장된 점 전체로 재서 조금 다름)
    for c in configs:
        nn = df[(df['config'] == c) & (df['setting'] == 'none')]
        if len(nn):
            ref = np.array([errs[c][s][k] for s, k in zip(nn['set'], nn['k'])])
            print(f'  확인 {c}: infer_study와 RMSE 차이 최대 {np.abs(nn["rmse_mm"].values - ref).max():.2e} mm')

    summ = []
    for c in configs:
        for s in G['settings']:
            d = df[(df['config'] == c) & (df['setting'] == s)]
            rules = [('first', 1)] + [(r, k) for k in ks if k > 1 for r in ('medoid', 'minE', 'oracle')]
            for rule, k in rules:
                sel = pick(d, D[c], k, rule)
                sm = summarize(sel.to_dict('records')) if len(sel) else {'n': 0}
                sm.update({'config': c, 'setting': s, 'rule': rule if rule == 'first' else f'{rule}{k}',
                           'fail>5mm': float((sel['rmse_mm'] > 5).mean()),
                           'pred_pen_frac_median': float(sel['pred_pen_frac'].median()),
                           'pred_signed_p01_median': float(sel['pred_signed_p01'].median())})
                summ.append(sm)
    sm = pd.DataFrame(summ)
    sm.to_csv(os.path.join(out, 'summary.csv'), index=False, encoding='utf-8-sig')
    cols = ['config', 'setting', 'rule', 'rmse_mm_median', 'rmse<2.0mm', 'rmse<5.0mm', 'rot_err_deg_median',
            'pred_pen_frac_median', 'pred_signed_p01_median']
    print(sm[cols].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
