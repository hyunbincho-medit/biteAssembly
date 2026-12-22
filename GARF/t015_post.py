"""T-015-E009: 후처리 결과를 예측 접촉 비율로 고르는 규칙 (MOCA T-014-E020 방식, val 전용).

실행 (저장소 최상위에서, garf 환경):
  # 1) 후처리 행 만들기: eval 폴더의 pred_{variant}.csv(또는 --pred 접두어) 답에 여러 후처리 설정을 적용
  python GARF/t015_post.py refine --dirs t015_e004_val,t015_e006_raw_val --pred pred
  # 2) 규칙 고르기(--tune 폴더들)와 확인(--check 폴더들)
  python GARF/t015_post.py rules --tune t015_e004_val,... --check t015_e006_raw_val,ft_base_val --out e009_rules
결과: GARF/runs/t015/eval/{dir}/post_{pred}_{variant}.csv, GARF/runs/t015/e009/{out}.json·.md

- 후처리는 refine/apply_garf.py의 SETTINGS와 bitedata.refine을 그대로 씁니다(파일 수정 없음).
  출발점 유지를 끈 l0 설정은 MOCA/refine_moca.py와 같은 값을 이 프로세스 안에서만 SETTINGS에 더합니다.
- 규칙 'P←F(τ)': 주 설정 P(l0)로 맞춘 뒤 예측 접촉 비율(pred_contact_frac, 정답 없이 계산)이 τ 미만이면 대체 설정 F 결과를 씁니다.
  τ=0이면 항상 P, τ=inf면 항상 F.
- τ와 (P, F)는 --tune 폴더들에서 미리 정한 기준으로 고르고, --check 폴더들에서 짝 bootstrap으로 기본(w07_a15_lp)과 비교합니다.
  고르는 기준: tune 폴더 평균의 full 중앙값이 가장 낮은 규칙. 단 full·cut 5 mm 초과 합이 기본(lp)보다 많으면 제외. 같으면 τ가 큰 쪽.
- 정답은 지표 계산에만 씁니다.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t015_eval as te  # noqa: E402
from garf_common import DEFAULT_INPUT, RUNS_DIR, gt_floating_sets  # noqa: E402
from t015_compare import paired  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EXTRA = {
    'w07_a15_l0': {'sigma': 0.7, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.0, 'lam_r': 0.0},
    'w05_a15_l0': {'sigma': 0.5, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.0, 'lam_r': 0.0},
}
for _k, _v in EXTRA.items():
    if _k in te.SETTINGS:
        assert te.SETTINGS[_k] == _v, _k
    te.SETTINGS[_k] = _v
SETTINGS = ['none', 'w07_a15_lp', 'w07_a15_lq', 'w07_a15_l0', 'w05_a15_l0']
BASE = 'w07_a15_lp'
PRIMARY = ['w07_a15_l0', 'w05_a15_l0']
FALLBACK = ['w07_a15_lp', 'w07_a15_lq']
TAUS = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, float('inf')]
EVAL = os.path.join(te.T015_DIR, 'eval')
OUT = os.path.join(te.T015_DIR, 'e009')


def cmd_refine(a):
    te.G.update(inp=dict(DEFAULT_INPUT), num_points=2500, settings=SETTINGS)
    for d in a.dirs.split(','):
        for variant in ('full', 'cut'):
            src = os.path.join(EVAL, d, f'{a.pred}_{variant}.csv')
            dst = os.path.join(EVAL, d, f'post_{a.pred}_{variant}.csv')
            if os.path.exists(dst) and not a.force:
                print(f'있음, 건너뜀: {dst}', flush=True)
                continue
            pred = pd.read_csv(src, encoding='utf-8-sig')
            jobs = [(r['set'], variant, np.array([r[f'p{k:02d}'] for k in range(16)], np.float64).reshape(4, 4))
                    for _, r in pred.iterrows()]
            t0 = time.time()
            with Pool(a.workers) as pool:
                rr = [x for xs in pool.imap(te.refine_job, jobs, chunksize=2) for x in xs]
            df = pd.DataFrame(rr)
            extra = [c for c in ('consensus_mm', 'pick_k') if c in pred]
            if extra:
                df = df.merge(pred[['set'] + extra], on='set', how='left')
            df.to_csv(dst, index=False, encoding='utf-8-sig')
            nn = df[df['setting'] == 'none'].set_index('set')
            chk = float(np.nanmax(np.abs(nn.loc[pred['set'], 'rmse_mm'].values - pred['rmse_mm'].values)))
            print(f'{d} {variant}: {len(pred)}세트 × {len(SETTINGS)}설정, {time.time() - t0:.0f}s, none 대 pred 최대 차 {chk:.2e}',
                  flush=True)


def load_post(d, pred, variant):
    df = pd.read_csv(os.path.join(EVAL, d, f'post_{pred}_{variant}.csv'), encoding='utf-8-sig')
    return {s: g.set_index('set') for s, g in df.groupby('setting')}


def apply_rule(P, primary, fallback, tau):
    """세트별로 고른 행(DataFrame, index=set)."""
    p, f = P[primary], P[fallback].loc[P[primary].index]
    use_f = (p['pred_contact_frac'] < tau) | p['rmse_mm'].isna()
    out = p.copy()
    out.loc[use_f] = f.loc[use_f]
    out['used_fallback'] = use_f
    return out


def stats(r):
    x = r['rmse_mm']
    return {'median': float(x.median()), 'mean': float(x.mean()), 'p90': float(x.quantile(0.9)),
            'lt1': float((x < 1).mean()), 'n_gt5': int((x > 5).sum() + x.isna().sum())}


def rule_names():
    yield ('base', BASE, BASE, float('inf'))
    for s in SETTINGS[1:]:
        yield (f'only:{s}', s, s, 0.0)
    for P in PRIMARY:
        for F in FALLBACK:
            for t in TAUS[1:-1]:
                yield (f'{P}<-{F}@{t}', P, F, t)


def cmd_rules(a):
    os.makedirs(OUT, exist_ok=True)
    tune = a.tune.split(',')
    check = a.check.split(',') if a.check else []
    data = {(d, v): load_post(d, a.pred, v) for d in tune + check for v in ('full', 'cut')}
    rows = []
    for (name, P, F, t) in rule_names():
        for d in tune + check:
            for v in ('full', 'cut'):
                r = apply_rule(data[(d, v)], P, F, t)
                rows.append({'rule': name, 'primary': P, 'fallback': F, 'tau': t, 'dir': d, 'variant': v,
                             'frac_fallback': float(r['used_fallback'].mean()), **stats(r)})
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, f'{a.out}_table.csv'), index=False, encoding='utf-8-sig')
    # 고르기 (tune만)
    tt = tab[tab['dir'].isin(tune)]
    agg = tt.pivot_table(index='rule', columns='variant', values=['median', 'n_gt5'], aggfunc={'median': 'mean',
                                                                                           'n_gt5': 'sum'})
    gt5_total = agg[('n_gt5', 'full')] + agg[('n_gt5', 'cut')]
    base_total = gt5_total['base']
    cand = agg[(gt5_total <= base_total) & agg.index.str.contains('<-')]
    meta_rules = {n: (P, F, t) for n, P, F, t in rule_names()}
    if len(cand):
        cand = cand.assign(tau=[meta_rules[n][2] for n in cand.index])
        cand = cand.sort_values([('median', 'full'), 'tau'], ascending=[True, False])
        chosen = cand.index[0]
    else:
        chosen = 'base'
    P, F, t = meta_rules[chosen]
    res = {'tune': tune, 'check': check, 'pred': a.pred, 'chosen': chosen, 'primary': P, 'fallback': F, 'tau': t,
           'tune_agg': {n: {'median_full': float(agg.loc[n, ('median', 'full')]),
                            'median_cut': float(agg.loc[n, ('median', 'cut')]),
                            'gt5_full': int(agg.loc[n, ('n_gt5', 'full')]), 'gt5_cut': int(agg.loc[n, ('n_gt5', 'cut')])}
                        for n in agg.index if n in ('base', chosen) or n.startswith('only:')},
           'check_results': {}}
    floating = gt_floating_sets(0.5, 'val')
    for d in check:
        res['check_results'][d] = {}
        for v in ('full', 'cut'):
            Pd = data[(d, v)]
            b = Pd[BASE]
            for name in [chosen, 'only:w07_a15_l0', 'only:w05_a15_l0', 'only:w07_a15_lq']:
                PP, FF, tt_ = meta_rules[name]
                r = apply_rule(Pd, PP, FF, tt_)
                pr = paired(b.loc[r.index, 'rmse_mm'].values, r['rmse_mm'].values)
                res['check_results'][d][f'{v}/{name}'] = {
                    'base': stats(b), 'rule': stats(r), 'frac_fallback': float(r['used_fallback'].mean()),
                    'paired_vs_base': pr,
                    'median_nofloat': float(r.loc[~r.index.isin(floating), 'rmse_mm'].median())}
    json.dump(res, open(os.path.join(OUT, f'{a.out}.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1,
              default=float)
    print(f'선택된 규칙: {chosen} (tune {tune})')
    for d, rr in res['check_results'].items():
        for k, v in rr.items():
            pr = v['paired_vs_base']
            print(f'  {d} {k}: 기본 {v["base"]["median"]:.3f} → {v["rule"]["median"]:.3f} mm '
                  f'(차 {pr["d_median"]:+.3f} [{pr["d_median_ci"][0]:+.3f}, {pr["d_median_ci"][1]:+.3f}]), '
                  f'평균 {v["base"]["mean"]:.3f} → {v["rule"]["mean"]:.3f}, >5mm {v["base"]["n_gt5"]} → {v["rule"]["n_gt5"]}, '
                  f'대체 사용 {100 * v["frac_fallback"]:.0f}%')


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('refine')
    r.add_argument('--dirs', required=True)
    r.add_argument('--pred', default='pred')
    r.add_argument('--workers', type=int, default=24)
    r.add_argument('--force', action='store_true')
    q = sp.add_parser('rules')
    q.add_argument('--tune', required=True)
    q.add_argument('--check', default='')
    q.add_argument('--pred', default='pred')
    q.add_argument('--out', required=True)
    a = ap.parse_args()
    for d in (getattr(a, 'dirs', '') or getattr(a, 'tune', '') + ',' + getattr(a, 'check', '')).split(','):
        if d.endswith('_test'):
            raise SystemExit('T-015 추가 실험은 val만 씁니다.')
    {'refine': cmd_refine, 'rules': cmd_rules}[a.cmd](a)


if __name__ == '__main__':
    main()
