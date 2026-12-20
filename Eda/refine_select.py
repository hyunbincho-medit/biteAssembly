"""Eda 답 K개를 후처리한 뒤, 후처리 후 자세끼리의 거리로 답을 고르는 규칙을 비교합니다 (T-013 E013). 학습 없음, CPU.

refine_eda.py(E010)는 후처리 전 거리로 medoid를 골랐습니다. 여기서는 후처리 뒤 상악 자세 A_k(GT 좌표, mm)를 남기고
답끼리 상악 점의 RMS 거리 Dpost[K,K]로 고릅니다. 후처리 계산은 refine/apply_garf.py의 run과 같은 순서
(sample_pair → to_world → rf.refine → to_pred → evaluate_pair)이며, 공통 코드는 수정하지 않습니다.

실행 (저장소 최상위에서, eda 환경; infer_study.py의 {config}_samples.npz가 있어야 함):
  python Eda/refine_select.py --exp_name e003_ft_bb --tag _e007 --config lin1_s20 --setting w07_a15_lp --workers 6
결과: runs/eval/refine_select/{exp}{tag}_{subset}_{setting}/ rows.csv, poses.npz(A_pre, A_post, Dpre, Dpost, e_data), summary.csv

고르기 (정답 없이, 처음 K개 중):
  first        첫 답
  medoid       후처리 전 거리 합 최소 (E010과 같음, 입력 좌표 거리 D)
  medoidP      후처리 후 거리 합 최소
  rmedoidP     후처리 후 거리를 cap(3 mm)에서 자른 합 최소 (뒤집힌 답 같은 먼 답의 영향을 줄임)
  modeP        후처리 후 1 mm 안 이웃이 가장 많은 답 (같으면 거리 합 최소)
  oracle       참고 상한 (정답 사용)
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
import refine_eda  # noqa: E402,F401  (Eda 전용 설정을 ag.SETTINGS에 등록)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from bitedata import refine as rf  # noqa: E402
from bitedata.metrics import evaluate_pair, summarize  # noqa: E402
from bitedata.monitor import INPUT_KEYS  # noqa: E402
from bitedata.poses import pose_rng, sample_pair, stored_in_pose  # noqa: E402

RUNS_DIR = os.path.join(HERE, 'runs')
G = {}
CAP_MM = 3.0
TAU_MM = 1.0


def pose_dist(As, up):
    """상악 자세들 As[K,4,4]끼리 상악 점 RMS 거리[K,K] (mm)."""
    Q = np.stack([rf.apply(A, up) for A in As])                       # K,N,3
    K = len(As)
    D = np.zeros((K, K))
    for i in range(K):
        D[i] = np.sqrt(((Q - Q[i]) ** 2).sum(-1).mean(-1))
    return D


def run(job):
    name, Ts = job
    inp, num_points, kw = G['inp'], G['num_points'], ag.SETTINGS[G['setting']]
    sc = inp['scale_mm']
    z = np.load(os.path.join(inp['points_dir'], name + '.npz'))
    pair = sample_pair(z, pose_rng(name, inp['pose_seed']), num_points, cut_prob=0.0, rot_mode=inp['rot_mode'],
                       max_deg=inp['max_deg'], trans_mm=inp['trans_mm'], scale=sc)
    ev = stored_in_pose(z, pair, sc)
    up, lp, ln = (np.asarray(z[k], np.float64) for k in ('upper_full_p', 'lower_full_p', 'lower_full_n'))
    ln = ln / np.linalg.norm(ln, axis=1, keepdims=True)
    tree = cKDTree(lp)
    c0 = up.mean(0)
    p = {**rf.DEFAULTS, **kw}
    rows, A_pre, A_post, E = [], [], [], []
    for k, T in enumerate(Ts):
        A0 = rf.to_world(T, pair['N_ref'], pair['N_src'])
        A, info = rf.refine(up, lp, ln, A0, tree=tree, **kw)
        e_data = rf.energy(up, lp, ln, A, A, tree, p, c0)[0]
        m = evaluate_pair(ev, rf.to_pred(A, pair['N_ref'], pair['N_src']), sc)
        rows.append({'set': name, 'k': k, 'e_data': e_data, 'iters': info.get('iters', 0), **m})
        A_pre.append(A0)
        A_post.append(A)
        E.append(e_data)
    A_pre, A_post = np.stack(A_pre), np.stack(A_post)
    return name, rows, A_pre, A_post, pose_dist(A_pre, up), pose_dist(A_post, up), np.array(E)


def choose(rule, K, Dpre_in, Dpost, err):
    """세트 하나에서 고른 답 번호. Dpre_in: infer_study의 입력 좌표 거리 D."""
    if rule == 'first':
        return 0
    if rule == 'oracle':
        return int(np.argmin(err[:K]))
    if rule == 'medoid':
        return int(np.argmin(Dpre_in[:K, :K].sum(1)))
    d = Dpost[:K, :K]
    if rule == 'medoidP':
        return int(np.argmin(d.sum(1)))
    if rule == 'rmedoidP':
        return int(np.argmin(np.minimum(d, CAP_MM).sum(1)))
    if rule == 'modeP':
        cnt = (d < TAU_MM).sum(1)
        cand = np.flatnonzero(cnt == cnt.max())
        return int(cand[np.argmin(d[cand].sum(1))])
    raise ValueError(rule)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--subset', default='val')
    ap.add_argument('--allow_test', action='store_true')
    ap.add_argument('--tag', default='')
    ap.add_argument('--config', default='lin1_s20')
    ap.add_argument('--setting', default='w07_a15_lp')
    ap.add_argument('--ks', default='5,10')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.subset == 'test' and not a.allow_test:
        sys.exit('test 분할은 --allow_test가 있어야 평가합니다 (최종 평가 전 사용 금지).')

    cfg_path = os.path.join(a.runs_dir, 'LOG', a.exp_name, 'bite_config.json')
    conf = json.load(open(cfg_path, encoding='utf-8')) if os.path.exists(cfg_path) else None
    G['inp'] = {k: conf['bite'][k] for k in INPUT_KEYS} if conf else dict(ag.DEFAULT_INPUT)
    G['num_points'] = conf['flags']['num_points'] if conf else 5000
    G['setting'] = a.setting
    src = os.path.join(a.runs_dir, 'eval', 'infer_study', f'{a.exp_name}{a.tag}_{a.subset}_full')
    out = a.out or os.path.join(a.runs_dir, 'eval', 'refine_select', f'{a.exp_name}{a.tag}_{a.subset}_{a.setting}')
    os.makedirs(out, exist_ok=True)

    s = np.load(os.path.join(src, f'{a.config}_samples.npz'))
    names = [str(n) for n in s['names']][: a.limit or None]
    jobs = [(n, s['Ts'][i]) for i, n in enumerate(names)]
    Din = {n: s['D'][i] for i, n in enumerate(names)}
    print(f'{a.exp_name} {a.subset} {len(names)}세트, {a.config}, 답 {s["Ts"].shape[1]}개, 후처리 {a.setting}, '
          f'점 {G["num_points"]}, 결과 {out}', flush=True)

    t0 = time.time()
    with Pool(a.workers) as pool:
        res = list(pool.imap(run, jobs, chunksize=2))
    rows = [r for x in res for r in x[1]]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'rows.csv'), index=False, encoding='utf-8-sig')
    np.savez_compressed(os.path.join(out, 'poses.npz'), names=np.array([x[0] for x in res]),
                        A_pre=np.stack([x[2] for x in res]), A_post=np.stack([x[3] for x in res]),
                        Dpre=np.stack([x[4] for x in res]), Dpost=np.stack([x[5] for x in res]),
                        e_data=np.stack([x[6] for x in res]))
    print(f'맞춤 {len(df)}건, {time.time() - t0:.0f}s', flush=True)

    by = {n: d.sort_values('k') for n, d in df.groupby('set')}
    post = {x[0]: x[5] for x in res}
    Kmax = s['Ts'].shape[1]
    ks = sorted({int(k) for k in a.ks.split(',') if int(k) <= Kmax})
    summ, pick_rows = [], []
    for rule, K in [('first', 1)] + [(r, k) for k in ks for r in ('medoid', 'medoidP', 'rmedoidP', 'modeP', 'oracle')]:
        sel = []
        for n in names:
            d = by[n]
            j = choose(rule, K, Din[n], post[n], d['rmse_mm'].values)
            sel.append(d.iloc[j].to_dict())
            pick_rows.append({'set': n, 'rule': rule if rule == 'first' else f'{rule}{K}', 'k': j})
        sel = pd.DataFrame(sel)
        sm = summarize(sel.to_dict('records'))
        sm.update({'config': a.config, 'setting': a.setting, 'rule': rule if rule == 'first' else f'{rule}{K}',
                   'fail>5mm': float((sel['rmse_mm'] > 5).mean()), 'rot>90': float((sel['rot_err_deg'] > 90).mean()),
                   'rmse_mm_p95': float(sel['rmse_mm'].quantile(0.95))})
        summ.append(sm)
    pd.DataFrame(pick_rows).to_csv(os.path.join(out, 'picks.csv'), index=False, encoding='utf-8-sig')
    sm = pd.DataFrame(summ)
    sm.to_csv(os.path.join(out, 'summary.csv'), index=False, encoding='utf-8-sig')
    cols = ['rule', 'rmse_mm_median', 'rmse_mm_mean', 'rmse_mm_p95', 'rmse<1.0mm', 'rmse<2.0mm', 'fail>5mm', 'rot>90']
    print(sm[cols].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
