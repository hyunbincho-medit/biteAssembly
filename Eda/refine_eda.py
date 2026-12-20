"""Eda 답(infer_study의 답 K개)에 접촉 기반 후처리(bitedata/refine.py)를 적용하고 설정과 답 고르기를 비교합니다. 학습 없음, CPU.

refine/apply_garf.py의 계산 함수(run, pick, SETTINGS)를 그대로 가져다 쓰고, 입력 경로만 Eda 결과로 바꿉니다.
알고리즘·지표 코드는 수정하지 않습니다.

실행 (저장소 최상위에서, eda 환경; Eda/infer_study.py를 먼저 돌려 {config}_samples.npz가 있어야 함):
  python Eda/refine_eda.py --exp_name e003_ft_bb --configs lin1_s20 --workers 6
결과: runs/eval/refine/{exp}{tag}_{subset}/ rows.csv, summary.csv (apply_garf.py와 같은 형식)

- full만 지원합니다(맞춤에 저장된 full 점, 턱당 8,192점을 씀). 입력 자세·지표는 eval_bite.py·infer_study.py와 같습니다.
- 고르기: first, medoid{K}(후처리 전 거리), minE{K}(맞춘 뒤 맞물림 에너지 최소), oracle{K}(정답 필요, 참고 상한).
- Eda 오차가 GARF보다 커서 더 넓은 범위에서 끌어오는 설정(w10_a30, w15_a30)을 추가로 둡니다.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'refine'))
import apply_garf as ag  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from bitedata.metrics import summarize  # noqa: E402
from bitedata.monitor import INPUT_KEYS  # noqa: E402

RUNS_DIR = os.path.join(HERE, 'runs')
ag.SETTINGS.update({
    'w10_a30': {'sigma': 1.0, 'sigma0': 3.0, 'band': 5.0, 'lam_t': 0.001, 'lam_r': 1.0},
    'w15_a30': {'sigma': 1.5, 'sigma0': 3.0, 'band': 5.0, 'lam_t': 0.0005, 'lam_r': 0.5},
    # T-013 E012: 모든 맞춤이 반복 상한 30에 닿았으므로 반복 수와 시작 범위만 바꾼다(끝 σ 0.7·출발점 유지 항은 w07_a15_lp와 같음).
    'w07_a15_lp_i60': {'sigma': 0.7, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.001, 'lam_r': 1.0, 'iters': 60},
    'w07_a20_lp': {'sigma': 0.7, 'sigma0': 2.0, 'band': 4.0, 'lam_t': 0.001, 'lam_r': 1.0},
    'w07_a30_lp': {'sigma': 0.7, 'sigma0': 3.0, 'band': 5.0, 'lam_t': 0.001, 'lam_r': 1.0},
    'w07_a30_lp_i60': {'sigma': 0.7, 'sigma0': 3.0, 'band': 5.0, 'lam_t': 0.001, 'lam_r': 1.0, 'iters': 60},
    # T-013 E014: 후처리 뒤 접촉 비율이 GT의 약 2배(E008)라, 목표 틈(gap, mm)을 두어 덜 물리게 한다(나머지는 w07_a15_lp와 같음).
    'w07_a15_lp_g01': {'sigma': 0.7, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.001, 'lam_r': 1.0, 'gap': 0.1},
    'w07_a15_lp_g02': {'sigma': 0.7, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.001, 'lam_r': 1.0, 'gap': 0.2},
    'w07_a15_lp_g03': {'sigma': 0.7, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.001, 'lam_r': 1.0, 'gap': 0.3},
})
DEFAULT_SETTINGS = 'none,w05_a15_lp,w07_a15_lp,w10_a20,w10_a30,w15_a30'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--subset', default='val')
    ap.add_argument('--allow_test', action='store_true')
    ap.add_argument('--tag', default='')
    ap.add_argument('--configs', default='lin1_s20')
    ap.add_argument('--settings', default=DEFAULT_SETTINGS)
    ap.add_argument('--ks', default='5,10')
    ap.add_argument('--n_answers', type=int, default=0, help='세트마다 처음 몇 개 답만 맞출지 (0 = 전부)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.subset == 'test' and not a.allow_test:
        sys.exit('test 분할은 --allow_test가 있어야 평가합니다 (최종 평가 전 사용 금지).')

    cfg_path = os.path.join(a.runs_dir, 'LOG', a.exp_name, 'bite_config.json')
    conf = json.load(open(cfg_path, encoding='utf-8')) if os.path.exists(cfg_path) else None
    ag.G['inp'] = {k: conf['bite'][k] for k in INPUT_KEYS} if conf else dict(ag.DEFAULT_INPUT)
    ag.G['num_points'] = conf['flags']['num_points'] if conf else 5000
    ag.G['settings'] = a.settings.split(',')
    configs = a.configs.split(',')
    src = os.path.join(a.runs_dir, 'eval', 'infer_study', f'{a.exp_name}{a.tag}_{a.subset}_full')
    out = a.out or os.path.join(a.runs_dir, 'eval', 'refine', f'{a.exp_name}{a.tag}_{a.subset}')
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
    print(f'{a.exp_name} {a.subset} {len(names)}세트, config {configs}, 답 {K}개, 후처리 {ag.G["settings"]}, '
          f'점 {ag.G["num_points"]}, 결과 {out}', flush=True)

    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = [r for rr in pool.imap(ag.run, jobs, chunksize=2) for r in rr]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'rows.csv'), index=False, encoding='utf-8-sig')
    print(f'맞춤 {len(df)}건, {time.time() - t0:.0f}s', flush=True)
    for c in configs:
        nn = df[(df['config'] == c) & (df['setting'] == 'none')]
        if len(nn):
            ref = np.array([errs[c][s][k] for s, k in zip(nn['set'], nn['k'])])
            print(f'  확인 {c}: infer_study와 RMSE 차이 최대 {np.abs(nn["rmse_mm"].values - ref).max():.2e} mm')

    summ = []
    for c in configs:
        for s in ag.G['settings']:
            d = df[(df['config'] == c) & (df['setting'] == s)]
            rules = [('first', 1)] + [(r, k) for k in ks if k > 1 for r in ('medoid', 'minE', 'oracle')]
            for rule, k in rules:
                sel = ag.pick(d, D[c], k, rule)
                sm = summarize(sel.to_dict('records')) if len(sel) else {'n': 0}
                sm.update({'config': c, 'setting': s, 'rule': rule if rule == 'first' else f'{rule}{k}',
                           'fail>5mm': float((sel['rmse_mm'] > 5).mean()),
                           'rot>90': float((sel['rot_err_deg'] > 90).mean()),
                           'rmse_mm_p95': float(sel['rmse_mm'].quantile(0.95)),
                           'pred_pen_frac_median': float(sel['pred_pen_frac'].median()),
                           'pred_signed_p01_median': float(sel['pred_signed_p01'].median())})
                summ.append(sm)
    sm = pd.DataFrame(summ)
    sm.to_csv(os.path.join(out, 'summary.csv'), index=False, encoding='utf-8-sig')
    cols = ['config', 'setting', 'rule', 'rmse_mm_median', 'rmse_mm_mean', 'rmse<2.0mm', 'rmse<5.0mm',
            'rot_err_deg_median', 'pred_pen_frac_median', 'pred_signed_p01_median']
    print(sm[cols].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
