"""학습한 Eda 모델을 고정 자세의 val/test 분할로 평가합니다 (bitedata 공통 지표, mm). BiTr·RPF·GARF eval_bite.py와 같은 결과 형식.

실행 (저장소 최상위에서, eda 환경):
  python Eda/eval_bite.py --exp_name e003_ft_match2l --subset val                        # best.pt, EMA, full·cut
  python Eda/eval_bite.py --exp_name e003_ft_match2l --subset val --ckpt last --weights model
  python Eda/eval_bite.py --exp_name zs_match2l --ckpt Match2L --subset val                # 공개 가중치 그대로
  python Eda/eval_bite.py --exp_name e003_ft_match2l --subset val --steps 50 --order 41 --tag _s50o41
  python Eda/eval_bite.py --exp_name e003_ft_match2l --subset test --allow_test           # 최종 평가 (E008에서 한 번)
결과: runs/eval/{exp}{tag}_{subset}_{variant}.csv (세트별 지표, 예측 행렬 p00..p15), runs/eval/{exp}{tag}_{subset}_summary.json

- 입력 자세는 세트 이름 + pose_seed로 고정(모든 모델 공통). 지표는 저장된 8,192점 전체로 계산합니다.
- 생성 초기 잡음은 (--seed, 세트 이름, 답 번호)로 고정합니다. --sigma는 초기 이동 잡음(원본 a.txt test는 0).
- --n_samples K>1: 기본 지표는 첫 번째 답입니다. 추가 열:
    rmse_best_mm(정답으로 고른 최선, 참고 상한), spread_mm(답끼리 평균 RMSE),
    rmse_medoid_mm(다른 답들과 상악 위치 차이 합이 가장 작은 답, 정답 없이 고름),
    rmse_mean_mm(K개 자세 평균: 이동 평균, 회전은 행렬 평균을 SVD로 직교화).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eda_common import DEFAULT_INPUT, PUBLIC, RUNS_DIR, build_args, build_model, predict_pairs  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from bitedata.metrics import point_rmse_mm, summarize  # noqa: E402
from bitedata.monitor import evaluate_sets  # noqa: E402


def mean_pose(Ts):
    T = np.mean(Ts, 0)
    U, _, Vt = np.linalg.svd(T[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, T[:3, 3]
    return out


def load(exp_dir_ck, ckpt, weights, args):
    if ckpt in PUBLIC:
        model, path = build_model(args, ckpt)
        return model, path, 'public'
    path = {'best': os.path.join(exp_dir_ck, 'best.pt'), 'last': os.path.join(exp_dir_ck, 'last.pt')}.get(ckpt, ckpt)
    ck = torch.load(path, map_location='cpu')
    model, _ = build_model(args, None)
    model.load_state_dict(ck['model'])
    if weights == 'ema':
        from torch_ema import ExponentialMovingAverage
        ema = ExponentialMovingAverage(model.parameters(), decay=0.9999)
        ema.load_state_dict(ck['ema'])
        ema.copy_to(model.parameters())
    return model, path, ck.get('epoch')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--subset', default='val')
    ap.add_argument('--allow_test', action='store_true', help='test 분할 평가는 이 옵션이 있어야만 (E008 최종 평가)')
    ap.add_argument('--variants', default='full,cut')
    ap.add_argument('--ckpt', default='best', help='best | last | 공개 이름 | 파일 경로')
    ap.add_argument('--weights', default='ema', help='model | ema (학습 체크포인트일 때)')
    ap.add_argument('--num_points', type=int, default=0, help='턱당 점 수 (0이면 학습 설정, 없으면 5000)')
    ap.add_argument('--steps', type=int, default=10)
    ap.add_argument('--order', type=int, default=1, help='1 Euler | 2 Heun | 4 RK4 | 41 RK4 3/8 (원본 test)')
    ap.add_argument('--sigma', type=float, default=0.0)
    ap.add_argument('--n_samples', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--batch_size', type=int, default=8)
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
    print(f'체크포인트: {ck} (epoch {epoch}, {a.weights if epoch != "public" else "public"})')

    split = pd.read_csv(DEFAULT_INPUT['split_csv'], encoding='utf-8-sig')
    names = split.loc[split['split'] == a.subset, 'set'].tolist()
    if a.limit:
        names = names[:a.limit]
    out_dir = os.path.join(a.runs_dir, 'eval')
    os.makedirs(out_dir, exist_ok=True)
    name = a.exp_name + a.tag
    summary = {'exp_name': a.exp_name, 'ckpt': ck, 'epoch': epoch, 'weights': a.weights, 'subset': a.subset,
               'num_points': num_points, 'steps': a.steps, 'order': a.order, 'sigma': a.sigma,
               'n_samples': a.n_samples, 'seed': a.seed, 'input': DEFAULT_INPUT,
               'gpu': torch.cuda.get_device_name(0), 'time_kst': time.strftime('%Y-%m-%d %H:%M:%S')}
    sc = DEFAULT_INPUT['scale_mm']

    for variant in a.variants.split(','):
        extra = {}

        def predict_batch(pairs):
            Ts = predict_pairs(model, pairs, args, a.steps, a.order, a.sigma, a.seed, n_samples=a.n_samples)
            if a.n_samples > 1:
                for b, p in enumerate(pairs):
                    Tk = [np.asarray(Ts[k][b]) for k in range(a.n_samples)]
                    T_gt = p['transform'].astype(np.float64)
                    src = p['src_points']
                    errs = [point_rmse_mm(src, T, T_gt, sc) for T in Tk]
                    D = np.array([[point_rmse_mm(src, Tk[i], Tk[j], sc) for j in range(len(Tk))] for i in range(len(Tk))])
                    med = int(np.argmin(D.sum(1)))
                    extra[p['set']] = {'rmse_best_mm': min(errs), 'best_k': int(np.argmin(errs)),
                                       'spread_mm': float(D[np.triu_indices(len(Tk), 1)].mean()),
                                       'rmse_medoid_mm': errs[med], 'medoid_k': med,
                                       'rmse_mean_mm': point_rmse_mm(src, mean_pose(Tk), T_gt, sc)}
            return Ts[0]

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        rows = evaluate_sets(names, predict_batch, DEFAULT_INPUT, num_points,
                             cut_prob=1.0 if variant == 'cut' else 0.0, batch_size=a.batch_size)
        torch.cuda.synchronize()
        sec = (time.time() - t0) / max(len(rows), 1)
        for r in rows:
            r.update(extra.get(r['set'], {}))
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out_dir, f'{name}_{a.subset}_{variant}.csv'), index=False, encoding='utf-8-sig')
        ok = df[df['rmse_mm'].notna()] if 'rmse_mm' in df else df.iloc[:0]
        s = summarize(ok.to_dict('records'))
        s.update({'n_nan': int(len(df) - len(ok)), 'sec_per_pair': sec, 'batch_size': a.batch_size,
                  'peak_vram_gb': torch.cuda.max_memory_allocated() / 1e9,
                  'rmse_mm_p95': float(ok['rmse_mm'].quantile(0.95)),
                  'rot>90': float((ok['rot_err_deg'] > 90).mean()),
                  'rot_err_deg_p95': float(ok['rot_err_deg'].quantile(0.95)),
                  'trans_err_mm_p95': float(ok['trans_err_mm'].quantile(0.95))})
        if a.n_samples > 1:
            for k in ('rmse_best_mm', 'rmse_medoid_mm', 'rmse_mean_mm', 'spread_mm'):
                s[f'{k}_median'] = float(df[k].median())
            for k in ('rmse_best_mm', 'rmse_medoid_mm', 'rmse_mean_mm'):
                s[f'{k}<2.0mm'] = float((df[k] < 2).mean())
        summary[variant] = s
        print(f'[{variant}] ' + ', '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in s.items()))
    with open(os.path.join(out_dir, f'{name}_{a.subset}_summary.json'), 'w', encoding='utf-8') as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()
