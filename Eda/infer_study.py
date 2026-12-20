"""Eda 추론 방식 비교 (학습 없음): 시간 격자 × 적분 차수 × 단계 수 × 답 고르기. GARF/infer_study.py와 같은 결과 형식.

실행 (저장소 최상위에서, eda 환경):
  python Eda/infer_study.py --exp_name e003_ft_bb --configs lin1_s20 --n_samples 10            # 답 10개, 고르기 비교
  python Eda/infer_study.py --exp_name e003_ft_bb --configs lin1_s10,poly1_s10,exp1_s10 --n_samples 1
  python Eda/infer_study.py --exp_name e003_ft_bb --subset test --allow_test --configs lin1_s20   # 최종 평가(E008)에서만
결과: runs/eval/infer_study/{exp}{tag}_{subset}_{variant}/
  {config}_samples.npz   세트별 답 K개의 변환 Ts[N,K,4,4](src 입력 → ref 입력), 답끼리 거리 D[N,K,K](mm), 정답과의 거리 err[N,K](mm)
  {config}_{rule}.csv    고르기 방식별 세트 지표 (eval_bite.py와 같은 열)
  summary.csv            설정 × 방식별 요약 (utf-8-sig)

- 설정 이름: {격자}{차수}_s{단계 수}. 격자 lin(upstream 기본 균등) | poly(coe_f_poly 2, t=1 근처를 촘촘히) |
  exp(coe_f_exp −5, t=1 근처를 더 촘촘히). 차수 1 Euler | 2 Heun | 4 RK4 | 41 RK4 3/8(원본 a.txt test).
- 답 고르기 (정답 없이):
    first      첫 번째 답 (eval_bite.py 기본, 같은 seed면 같은 답)
    medoid{K}  처음 K개 중 다른 답들과의 상악 점 RMSE 합이 가장 작은 답
    mean{K}    처음 K개 자세의 평균 (이동은 산술 평균, 회전은 평균 행렬을 SVD로 회전에 투영)
  참고용 상한 oracle{K}: 처음 K개 중 정답에 가장 가까운 답 (정답이 필요하므로 실제로는 못 씀).
  답 k의 초기 잡음은 (seed, 세트 이름, k)로 고정되어 '처음 5개'는 답 5개만 만든 것과 같습니다.
- 입력 자세·점·지표는 eval_bite.py와 같습니다(세트 이름 + pose_seed 0, 턱당 학습 설정 점 수, 저장된 8,192점으로 지표).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eda_common import DEFAULT_INPUT, RUNS_DIR, build_args, predict_pairs  # noqa: E402
from eval_bite import load, mean_pose  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from bitedata.metrics import point_rmse_mm, summarize  # noqa: E402
from bitedata.monitor import evaluate_sets  # noqa: E402

GRIDS = {'lin': 'linear', 'poly': 'poly', 'exp': 'exp'}


def parse_config(c):
    g, s = c.split('_s')
    grid = next(k for k in sorted(GRIDS, key=len, reverse=True) if g.startswith(k))
    return GRIDS[grid], int(g[len(grid):]), int(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--subset', default='val')
    ap.add_argument('--allow_test', action='store_true', help='test 분할은 이 옵션이 있어야만 (E008 최종 평가)')
    ap.add_argument('--variant', default='full', help='full | cut')
    ap.add_argument('--ckpt', default='best')
    ap.add_argument('--weights', default='ema')
    ap.add_argument('--configs', default='lin1_s20')
    ap.add_argument('--n_samples', type=int, default=10)
    ap.add_argument('--ks', default='5,10', help='고르기에 쓸 답 개수들 (n_samples 이하)')
    ap.add_argument('--num_points', type=int, default=0)
    ap.add_argument('--sigma', type=float, default=0.0)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    if a.subset == 'test' and not a.allow_test:
        sys.exit('test 분할은 --allow_test가 있어야 평가합니다 (최종 평가 전 사용 금지).')

    cfg_path = os.path.join(a.runs_dir, 'LOG', a.exp_name, 'bite_config.json')
    conf = json.load(open(cfg_path, encoding='utf-8')) if os.path.exists(cfg_path) else None
    num_points = a.num_points or (conf['flags']['num_points'] if conf else 5000)
    args = build_args()
    model, ck, epoch = load(os.path.join(a.runs_dir, 'saved_model', a.exp_name), a.ckpt, a.weights, args)
    model = model.cuda().eval()
    split = pd.read_csv(DEFAULT_INPUT['split_csv'], encoding='utf-8-sig')
    names = split.loc[split['split'] == a.subset, 'set'].tolist()
    if a.limit:
        names = names[:a.limit]
    ks = [k for k in (int(x) for x in a.ks.split(',')) if 1 < k <= a.n_samples]
    cut_prob = {'full': 0.0, 'cut': 1.0}[a.variant]
    sc = DEFAULT_INPUT['scale_mm']
    out_dir = os.path.join(a.runs_dir, 'eval', 'infer_study', f'{a.exp_name}{a.tag}_{a.subset}_{a.variant}')
    os.makedirs(out_dir, exist_ok=True)
    print(f'체크포인트 {ck} (epoch {epoch}, {a.weights}), {a.subset} {a.variant} {len(names)}세트, 점 {num_points}, '
          f'답 {a.n_samples}개, 고르기 K={ks}, 결과 {out_dir}', flush=True)

    sum_path = os.path.join(out_dir, 'summary.csv')
    summary = pd.read_csv(sum_path, encoding='utf-8-sig').to_dict('records') if os.path.exists(sum_path) else []
    for config in a.configs.split(','):
        grid, order, steps = parse_config(config)
        cargs = argparse.Namespace(**dict(vars(args), t_test_type=grid))
        cache = {}

        def generate(pairs):
            Ts = predict_pairs(model, pairs, cargs, steps, order, a.sigma, a.seed, n_samples=a.n_samples)   # [K][B]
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

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        rows = evaluate_sets(names, generate, DEFAULT_INPUT, num_points, cut_prob=cut_prob, batch_size=a.batch_size)
        torch.cuda.synchronize()
        sec = (time.time() - t0) / len(names)
        vram = torch.cuda.max_memory_allocated() / 1e9
        np.savez_compressed(os.path.join(out_dir, f'{config}_samples.npz'), names=np.array(names),
                            Ts=np.stack([cache[n][0] for n in names]), D=np.stack([cache[n][1] for n in names]),
                            err=np.stack([cache[n][2] for n in names]))

        choices = {'first': None}
        for k in ks:
            choices[f'medoid{k}'] = {n: cache[n][0][int(np.argmin(cache[n][1][:k, :k].sum(1)))] for n in names}
            choices[f'mean{k}'] = {n: mean_pose(cache[n][0][:k]) for n in names}
            choices[f'oracle{k}'] = {n: cache[n][0][int(np.argmin(cache[n][2][:k]))] for n in names}
        for rule, pick in choices.items():
            rr = rows if pick is None else evaluate_sets(names, lambda pairs: [pick[p['set']] for p in pairs],
                                                         DEFAULT_INPUT, num_points, cut_prob=cut_prob,
                                                         batch_size=a.batch_size)
            df = pd.DataFrame(rr)
            df.to_csv(os.path.join(out_dir, f'{config}_{rule}.csv'), index=False, encoding='utf-8-sig')
            ok = df[df['rmse_mm'].notna()]
            s = summarize(ok.to_dict('records'))
            s.update({'config': config, 't_test_type': grid, 'order': order, 'num_steps': steps, 'rule': rule,
                      'n_samples': a.n_samples, 'ckpt': ck, 'epoch': epoch, 'weights': a.weights,
                      'num_points': num_points, 'sigma': a.sigma, 'seed': a.seed,
                      'n_nan': int(len(df) - len(ok)), 'fail>5mm': float((ok['rmse_mm'] > 5).mean()),
                      'rot>90': float((ok['rot_err_deg'] > 90).mean()),
                      'rmse_mm_p95': float(ok['rmse_mm'].quantile(0.95)),
                      'gen_sec_per_set': sec, 'peak_vram_gb': vram, 'gpu': torch.cuda.get_device_name(0),
                      'time_kst': time.strftime('%Y-%m-%d %H:%M:%S')})
            s.update({f'spread{k}_median': float(np.median([cache[n][1][:k, :k].sum() / (k * (k - 1)) for n in names]))
                      for k in ks})
            summary = [x for x in summary if not (x['config'] == config and x['rule'] == rule)] + [s]
            print(f'  {config:10s} {rule:9s} RMSE 중앙값 {s["rmse_mm_median"]:.3f}mm (평균 {s["rmse_mm_mean"]:.3f}, '
                  f'p95 {s["rmse_mm_p95"]:.2f}), <2mm {100 * s["rmse<2.0mm"]:.1f}%, <5mm {100 * s["rmse<5.0mm"]:.1f}%, '
                  f'회전 {s["rot_err_deg_median"]:.2f}°, >90° {100 * s["rot>90"]:.1f}%, 생성 {sec:.2f}s/세트', flush=True)
        pd.DataFrame(summary).to_csv(sum_path, index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
