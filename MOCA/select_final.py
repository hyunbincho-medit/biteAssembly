"""답 K개 저장본(eval_bite.py --save_samples)과 후처리 결과(refine_moca.py rows.csv) → 정답 없이 고른 세트별 CSV.

- 고르기: medoid{K} = 후처리 전 답끼리 거리(D) 합이 가장 작은 답 (정답 미사용). refine_moca.py의 medoid 규칙과 같습니다.
- 합의 거리(consensus_mm): medoid와 나머지 답의 평균 거리 (정답 미사용, 신뢰도 표시 후보).
- 출력 CSV는 compare_bite.py 입력 형식(set, rmse_mm, rot_err_deg, trans_err_mm, ...)이며, 지표 열은 후처리 rows.csv 값을 그대로 씁니다.

실행: python MOCA/select_final.py --samples .../s5_samples.npz --rows refine/.../rows.csv --setting w05_a15_l0 --k 10 --out x.csv
"""
import argparse
import json

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', required=True)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--setting', required=True)
    ap.add_argument('--config', default='s5')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--variant', default='')
    ap.add_argument('--flag_mm', type=float, default=2.0, help='합의 거리 > 이 값이면 low_confidence (val에서 정한 값)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    z = np.load(a.samples)
    names = [str(n) for n in z['names']]
    D = z['D'][:, :a.k, :a.k]
    med = D.sum(2).argmin(1)
    cons = D.sum(2).min(1) / max(a.k - 1, 1)
    r = pd.read_csv(a.rows, encoding='utf-8-sig')
    r = r[(r['setting'] == a.setting) & (r['config'] == a.config)]
    r = r.set_index(['set', 'k'])
    out = []
    for i, n in enumerate(names):
        row = r.loc[(n, int(med[i]))].to_dict()
        row.update({'set': n, 'variant': a.variant, 'medoid_k': int(med[i]), 'consensus_mm': float(cons[i]),
                    'low_confidence': bool(cons[i] > a.flag_mm), 'rule': f'medoid{a.k}', 'setting': a.setting})
        out.append(row)
    df = pd.DataFrame(out)
    cols = ['set', 'variant', 'rot_err_deg', 'trans_err_mm', 'rmse_mm'] + [c for c in df.columns if c not in
                                                                          ('set', 'variant', 'rot_err_deg', 'trans_err_mm', 'rmse_mm')]
    df = df[cols]
    df.to_csv(a.out, index=False, encoding='utf-8-sig')
    keep = ~df['low_confidence']
    rm = df['rmse_mm']
    s = {'n': len(df), 'rmse_median': float(rm.median()), 'rmse_mean': float(rm.mean()),
         'rmse_p95': float(rm.quantile(0.95)), '<1mm': float((rm < 1).mean()), '<2mm': float((rm < 2).mean()),
         'fail>5mm': float((rm > 5).mean()), 'rot>90': float((df['rot_err_deg'] > 90).mean()),
         'rot_median': float(df['rot_err_deg'].median()),
         'flag_mm': a.flag_mm, 'kept_frac': float(keep.mean()), 'kept_median': float(rm[keep].median()),
         'kept_mean': float(rm[keep].mean()), 'kept_fail>5mm': float((rm[keep] > 5).mean()),
         'flagged_fail>5mm': float((rm[~keep] > 5).mean()) if (~keep).any() else None}
    print(json.dumps(s, ensure_ascii=False))
    with open(a.out.replace('.csv', '_summary.json'), 'w', encoding='utf-8') as fp:
        json.dump(s, fp, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
