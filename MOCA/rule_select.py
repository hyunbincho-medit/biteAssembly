"""T-014-E023: 후처리 설정을 세트마다 정답 없이 고르는 규칙 비교 (저장된 답과 후처리 결과만 사용, CPU).

입력: eval_bite.py --save_samples 답(s5_samples.npz, 후처리 전 답끼리 거리 D)과 refine_moca.py rows.csv(설정별 결과).
고르기는 select_final.py와 같습니다: medoid{K} = D 합이 가장 작은 답, 합의 거리 = medoid와 나머지 답의 평균 거리.
규칙은 정답 없이 계산하는 값(합의 거리, 후처리 뒤 예측 접촉 비율)만 봅니다. 지표 열은 rows.csv 값을 그대로 씁니다.

규칙 이름
- 'set:{설정}'                  : 모든 세트에 한 설정
- 'gate:{주}:{대체}:{τ}'         : 주 설정 뒤 예측 접촉 비율 < τ이면 대체 설정 (E020 규칙의 일반형)
- 'conf:{낮은 신뢰}:{기본 규칙}' : 합의 거리 > flag_mm이면 낮은 신뢰 설정, 아니면 기본 규칙(set 또는 gate, '|'로 이음)

실행: python MOCA/rule_select.py --samples .../s5_samples.npz --rows .../rows.csv --variant full --out_dir DIR \
          --rules "set:w05_a15_l0,set:w07_a15_lp,gate:w05_a15_l0:w07_a15_lp:0.02,conf:none:set|w05_a15_l0"
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def pick(rule, r, n, k, cons, flag_mm):
    """rule → (설정 이름, 근거 문자열)."""
    kind, _, rest = rule.partition(':')
    if kind == 'set':
        return rest, 'set'
    if kind == 'gate':
        main, alt, tau = rest.split(':')
        frac = float(r.loc[(n, k, main), 'pred_contact_frac'])
        return (alt, 'gate_alt') if frac < float(tau) else (main, 'gate_main')
    if kind == 'conf':
        low, _, base = rest.partition(':')
        if cons > flag_mm:
            return low, 'low_conf'
        return pick(base.replace('|', ':'), r, n, k, cons, flag_mm)
    raise ValueError(rule)


def summarize(df):
    rm = df['rmse_mm']
    return {'n': len(df), 'rmse_median': float(rm.median()), 'rmse_mean': float(rm.mean()),
            'rmse_p95': float(rm.quantile(0.95)), '<1mm': float((rm < 1).mean()), '<2mm': float((rm < 2).mean()),
            'fail>5mm': float((rm > 5).mean()), 'n_fail>5mm': int((rm > 5).sum()),
            'rot>90': float((df['rot_err_deg'] > 90).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', required=True)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--rules', required=True, help='쉼표로 구분')
    ap.add_argument('--config', default='s5')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--variant', default='full')
    ap.add_argument('--flag_mm', type=float, default=2.0, help='합의 거리 문턱 (E014에서 정한 값)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--out_dir', required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    z = np.load(a.samples)
    names = [str(n) for n in z['names']]
    D = z['D'][:, :a.k, :a.k]
    med = D.sum(2).argmin(1)
    cons = D.sum(2).min(1) / max(a.k - 1, 1)
    r = pd.read_csv(a.rows, encoding='utf-8-sig')
    r = r[r['config'] == a.config].set_index(['set', 'k', 'setting']).sort_index()
    summary = {}
    for rule in a.rules.split(','):
        out = []
        for i, n in enumerate(names):
            k = int(med[i])
            setting, why = pick(rule, r, n, k, float(cons[i]), a.flag_mm)
            row = r.loc[(n, k, setting)].to_dict()
            row.update({'set': n, 'variant': a.variant, 'medoid_k': k, 'consensus_mm': float(cons[i]),
                        'rule': rule, 'setting': setting, 'why': why})
            out.append(row)
        df = pd.DataFrame(out)
        cols = ['set', 'variant', 'rot_err_deg', 'trans_err_mm', 'rmse_mm']
        df = df[cols + [c for c in df.columns if c not in cols]]
        safe = rule.replace(':', '_').replace('|', '_')
        df.to_csv(os.path.join(a.out_dir, f'{a.tag}{safe}_{a.variant}.csv'), index=False, encoding='utf-8-sig')
        s = summarize(df)
        s['why'] = df['why'].value_counts().to_dict()
        summary[rule] = s
        print(f'{rule:45s} 중앙값 {s["rmse_median"]:.3f} 평균 {s["rmse_mean"]:.3f} p95 {s["rmse_p95"]:.2f} '
              f'<1mm {s["<1mm"]:.3f} >5mm {s["fail>5mm"]:.3f} ({s["n_fail>5mm"]}) {s["why"]}', flush=True)
    with open(os.path.join(a.out_dir, f'{a.tag}summary_{a.variant}.json'), 'w', encoding='utf-8') as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
