"""여러 모델의 답 저장본을 합쳐 medoid를 고릅니다 (모델 앙상블, 정답 미사용, E017).

- 각 모델: eval_bite.py --save_samples의 s{steps}_samples.npz(Ts, D)와 refine_moca.py rows.csv(답마다 후처리한 지표).
- 모델 사이 거리는 eval_bite.py와 같은 정의(입력 자세의 상악 입력점 2,500개에서 두 변환의 RMSE)로 다시 계산합니다.
  입력점은 bitedata.monitor.evaluate_sets와 같은 sample_pair(pose_rng(set, pose_seed))로 다시 만듭니다.
  같은 모델 안의 거리는 저장된 D와 같아야 하며, 확인값(max_abs_diff_own_D)을 출력합니다.
- 고른 답의 지표는 해당 모델 rows.csv의 (set, k, setting) 행을 씁니다. 출력 CSV는 compare_bite.py 형식입니다.

실행: python MOCA/pool_select.py --variant full --samples a.npz,b.npz --rows a.csv,b.csv --setting w05_a15_l0 --out x.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import moca_bite as mb


def main():
    from bitedata import POINTS_DIR, SCALE_MM
    from bitedata.metrics import point_rmse_mm
    from bitedata.poses import pose_rng, sample_pair
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True, help='full | cut')
    ap.add_argument('--samples', required=True)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--setting', required=True)
    ap.add_argument('--config', default='s5')
    ap.add_argument('--k', type=int, default=10, help='모델마다 앞에서 쓸 답 수')
    ap.add_argument('--pose_seed', type=int, default=0)
    ap.add_argument('--flag_mm', type=float, default=2.0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    zs = [np.load(p) for p in a.samples.split(',')]
    rows = []
    for p in a.rows.split(','):
        r = pd.read_csv(p, encoding='utf-8-sig')
        rows.append(r[(r['setting'] == a.setting) & (r['config'] == a.config)].set_index(['set', 'k']))
    names = [str(n) for n in zs[0]['names']]
    for z in zs[1:]:
        assert [str(n) for n in z['names']] == names, '세트 순서가 다릅니다'
    cut_prob = 1.0 if a.variant == 'cut' else 0.0
    out, own_diff = [], 0.0
    for i, n in enumerate(names):
        zp = np.load(os.path.join(POINTS_DIR, n + '.npz'))
        pair = sample_pair(zp, pose_rng(n, a.pose_seed), mb.N_SURF, cut_prob=cut_prob, scale=SCALE_MM)
        Ts = np.concatenate([z['Ts'][i, :a.k] for z in zs])
        src = np.asarray(pair["src_points"])
        M = len(Ts)
        D = np.zeros((M, M))
        for x in range(M):
            for y in range(x + 1, M):
                D[x, y] = D[y, x] = point_rmse_mm(src, Ts[x], Ts[y], SCALE_MM)
        for m, z in enumerate(zs):
            own = D[m * a.k:(m + 1) * a.k, m * a.k:(m + 1) * a.k]
            own_diff = max(own_diff, float(np.abs(own - z['D'][i, :a.k, :a.k]).max()))
        j = int(D.sum(1).argmin())
        m, k = divmod(j, a.k)
        row = rows[m].loc[(n, k)].to_dict()
        cons = float(D[j].sum() / (M - 1))
        row.update({'set': n, 'variant': a.variant, 'model': m, 'medoid_k': k, 'consensus_mm': cons,
                    'low_confidence': cons > a.flag_mm, 'rule': f'pool_medoid{M}', 'setting': a.setting})
        out.append(row)
    df = pd.DataFrame(out)
    first = ['set', 'variant', 'rot_err_deg', 'trans_err_mm', 'rmse_mm']
    df = df[first + [c for c in df.columns if c not in first]]
    df.to_csv(a.out, index=False, encoding='utf-8-sig')
    rm = df['rmse_mm']
    keep = ~df['low_confidence']
    s = {'n': len(df), 'n_models': len(zs), 'k': a.k, 'setting': a.setting, 'variant': a.variant,
         'max_abs_diff_own_D': own_diff, 'rmse_median': float(rm.median()), 'rmse_mean': float(rm.mean()),
         '<1mm': float((rm < 1).mean()), '<2mm': float((rm < 2).mean()), 'fail>5mm': float((rm > 5).mean()),
         'rot>90': float((df['rot_err_deg'] > 90).mean()), 'model_share': df['model'].value_counts(normalize=True).sort_index().tolist(),
         'flag_mm': a.flag_mm, 'kept_frac': float(keep.mean()), 'kept_median': float(rm[keep].median()),
         'kept_fail>5mm': float((rm[keep] > 5).mean())}
    print(json.dumps(s, ensure_ascii=False))
    with open(a.out.replace('.csv', '_summary.json'), 'w', encoding='utf-8') as fp:
        json.dump(s, fp, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
