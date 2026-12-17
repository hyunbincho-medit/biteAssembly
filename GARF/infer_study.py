"""GARF 추론 방식 비교 (학습 없음): 첫 단계 초기화 × 생성 단계 수 × 답 고르기.

실행 (저장소 최상위에서, garf 환경):
  python GARF/infer_study.py --exp_name bite_garf_pub --subset val                         # 6가지 설정 × 답 10개
  python GARF/infer_study.py --exp_name bite_garf_pub --subset test --configs osi1_s20      # 고른 설정만 test에서 한 번
결과: runs/eval/infer_study/{exp}_{subset}/
  {config}_samples.npz   세트별 답 K개의 변환 Ts[N,K,4,4], 답끼리 거리 D[N,K,K](mm), 정답과의 거리 err[N,K](mm)
  {config}_{rule}.csv    고르는 방식별 세트 지표 (eval_bite.py와 같은 열)
  summary.csv            설정 × 방식별 요약 (utf-8-sig)

- 설정 이름: osi{0|1}_s{단계 수}. osi1 = 원본 eval.sh의 one-step 초기화(1단계로 대략 맞춘 뒤 그 자세에서 다시 생성).
- 답 고르기 (정답 없이):
    first      첫 번째 답 (eval_bite.py 기본)
    medoid{K}  처음 K개 중 다른 답들과의 평균 거리(상악 점 RMSE)가 가장 작은 답
    mean{K}    처음 K개 자세의 평균 (이동은 산술 평균, 회전은 평균 행렬을 SVD로 회전에 투영)
  참고용 상한 oracle{K}: 처음 K개 중 정답에 가장 가까운 답 (정답을 알아야 하므로 실제로는 못 씀).
  답 K개는 서로 독립이라 '처음 5개'는 답 5개만 만든 것과 같습니다.
- 입력 자세·점·지표는 eval_bite.py와 같습니다(세트 이름 + pose_seed로 고정, full, 턱당 학습 설정 점 수).
  잡음은 설정마다 --seed로 다시 고정합니다.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_bite import load_model  # noqa: E402
from garf_common import DEFAULT_INPUT, RUNS_DIR, predict_pairs  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from bitedata.metrics import point_rmse_mm, summarize  # noqa: E402
from bitedata.monitor import INPUT_KEYS, evaluate_sets  # noqa: E402

ALL_CONFIGS = 'osi0_s10,osi0_s20,osi0_s50,osi1_s10,osi1_s20,osi1_s50'


def mean_T(Ts):
    """변환 여러 개의 평균: 회전은 평균 행렬의 가장 가까운 회전(SVD), 이동은 평균."""
    R = np.mean([T[:3, :3] for T in Ts], 0)
    U, _, Vt = np.linalg.svd(R)
    d = np.sign(np.linalg.det(U @ Vt))
    out = np.eye(4)
    out[:3, :3] = U @ np.diag([1, 1, d]) @ Vt
    out[:3, 3] = np.mean([T[:3, 3] for T in Ts], 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--subset', default='val')
    ap.add_argument('--ckpt', default='best')
    ap.add_argument('--configs', default=ALL_CONFIGS)
    ap.add_argument('--n_samples', type=int, default=10)
    ap.add_argument('--ks', default='5,10', help='답 고르기에 쓸 답 개수들 (n_samples 이하)')
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    import torch

    cfg_path = os.path.join(a.runs_dir, 'LOG', a.exp_name, 'bite_config.json')
    conf = json.load(open(cfg_path, encoding='utf-8')) if os.path.exists(cfg_path) else None
    inp = {k: conf['bite'][k] for k in INPUT_KEYS} if conf else dict(DEFAULT_INPUT)
    num_points = conf['flags']['num_points'] if conf else 2500
    sc = inp['scale_mm']
    model, ck = load_model(a.ckpt, os.path.join(a.runs_dir, 'saved_model', a.exp_name))
    model = model.cuda().eval()
    split = pd.read_csv(inp['split_csv'], encoding='utf-8-sig')
    names = split.loc[split['split'] == a.subset, 'set'].tolist()
    if a.limit:
        names = names[:a.limit]
    ks = [int(k) for k in a.ks.split(',') if int(k) <= a.n_samples]
    out_dir = os.path.join(a.runs_dir, 'eval', 'infer_study', f'{a.exp_name}_{a.subset}')
    os.makedirs(out_dir, exist_ok=True)
    print(f'체크포인트 {ck}, {a.subset} {len(names)}세트, 답 {a.n_samples}개, 고르기 K={ks}, 결과 {out_dir}', flush=True)

    sum_path = os.path.join(out_dir, 'summary.csv')
    summary = pd.read_csv(sum_path, encoding='utf-8-sig').to_dict('records') if os.path.exists(sum_path) else []
    for config in a.configs.split(','):
        osi, steps = config.split('_')
        osi, steps = osi == 'osi1', int(steps[1:])
        torch.manual_seed(a.seed)
        cache = {}

        def generate(pairs):
            Ts = predict_pairs(model, pairs, a.n_samples, steps, osi)      # [K][B]
            for b, p in enumerate(pairs):
                Tk = np.stack([np.asarray(Ts[k][b], np.float64) for k in range(a.n_samples)])
                K = len(Tk)
                D = np.zeros((K, K))
                for i in range(K):
                    for j in range(i + 1, K):
                        D[i, j] = D[j, i] = point_rmse_mm(p['src_points'], Tk[i], Tk[j], sc)
                err = np.array([point_rmse_mm(p['src_points'], T, p['transform'].astype(np.float64), sc) for T in Tk])
                cache[p['set']] = (Tk, D, err)
            return [Ts[0][b] for b in range(len(pairs))]

        torch.cuda.synchronize()
        t0 = time.time()
        rows = evaluate_sets(names, generate, inp, num_points, cut_prob=0.0, batch_size=a.batch_size)
        sec = (time.time() - t0) / len(names)
        np.savez_compressed(os.path.join(out_dir, f'{config}_samples.npz'), names=np.array(names),
                            Ts=np.stack([cache[n][0] for n in names]), D=np.stack([cache[n][1] for n in names]),
                            err=np.stack([cache[n][2] for n in names]))

        choices = {'first': {n: cache[n][0][0] for n in names}}
        for k in ks:
            choices[f'medoid{k}'] = {n: cache[n][0][int(np.argmin(cache[n][1][:k, :k].sum(1)))] for n in names}
            choices[f'mean{k}'] = {n: mean_T(cache[n][0][:k]) for n in names}
            choices[f'oracle{k}'] = {n: cache[n][0][int(np.argmin(cache[n][2][:k]))] for n in names}
        for rule, pick in choices.items():
            rr = rows if rule == 'first' else evaluate_sets(names, lambda pairs: [pick[p['set']] for p in pairs], inp,
                                                            num_points, cut_prob=0.0, batch_size=a.batch_size)
            df = pd.DataFrame(rr)
            df.to_csv(os.path.join(out_dir, f'{config}_{rule}.csv'), index=False, encoding='utf-8-sig')
            s = summarize([r for r in rr if not r.get('nan')])
            s.update({'config': config, 'one_step_init': osi, 'num_steps': steps, 'rule': rule,
                      'n_nan': int(df.get('nan', pd.Series(dtype=bool)).fillna(False).sum()),
                      'fail>5mm': float((df['rmse_mm'] > 5).mean()), 'gen_sec_per_set': sec})
            s.update({f'spread{k}_median': float(np.median([cache[n][1][:k, :k].sum() / (k * (k - 1)) for n in names]))
                      for k in ks})
            summary = [x for x in summary if not (x['config'] == config and x['rule'] == rule)] + [s]
            print(f'  {config:9s} {rule:9s} RMSE 중앙값 {s["rmse_mm_median"]:.3f}mm, <2mm {100 * s["rmse<2.0mm"]:.1f}%, '
                  f'<5mm {100 * s["rmse<5.0mm"]:.1f}%, 회전 {s["rot_err_deg_median"]:.2f}°, 생성 {sec:.2f}s/세트', flush=True)
        pd.DataFrame(summary).to_csv(sum_path, index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
