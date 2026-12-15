"""학습한 RPF 모델을 고정 자세의 검증/테스트 분할로 평가합니다 (bitedata 공통 지표, mm). BiTr/eval_bite.py와 같은 결과 형식.

실행 (저장소 최상위에서, rpf 환경):
  python RPF/eval_bite.py --exp_name bite_rpf --subset test                  # best 체크포인트, full·cut
  python RPF/eval_bite.py --exp_name pretrained --ckpt pretrained --subset val   # 공개 가중치 그대로 (학습 전 출발점)
  python RPF/eval_bite.py --exp_name bite_rpf --subset test --n_samples 5    # 답 5개: best-of-5, 답끼리 퍼짐
결과: runs/eval/{exp}_{subset}_{variant}.csv (세트별 지표, 예측 행렬 p00..p15), runs/eval/{exp}_{subset}_summary.json

- 입력 자세는 세트 이름 + pose_seed로 고정(모든 모델 공통). 지표는 저장된 8,192점 전체로 계산.
- 생성 모델이라 sample마다 결과가 다릅니다. --seed로 잡음을 고정해 다시 돌려도 같은 결과가 나오게 합니다.
- --n_samples K>1이면 첫 번째 답을 기본 지표로 쓰고, 추가로
  rmse_best_mm(K개 중 정답에 가장 가까운 답, 정답을 아는 경우의 상한)과
  spread_mm(답끼리 상악 위치 차이의 평균 RMSE, 모델이 헷갈리는 정도)를 기록합니다.
"""
import argparse
import json
import os
import time

from rpf_common import PRETRAINED, RUNS_DIR, build_model, predict_pairs

import numpy as np
import pandas as pd
from bitedata import POINTS_DIR, SCALE_MM, SPLIT_CSV
from bitedata.metrics import point_rmse_mm, summarize
from bitedata.monitor import INPUT_KEYS, evaluate_sets

DEFAULT_INPUT = {'points_dir': POINTS_DIR, 'split_csv': SPLIT_CSV, 'rot_mode': 'so3', 'max_deg': 15.0,
                 'trans_mm': 10.0, 'scale_mm': SCALE_MM, 'pose_seed': 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--subset', default='test')
    ap.add_argument('--variants', default='full,cut')
    ap.add_argument('--ckpt', default='best', help='best | last | pretrained | 파일 경로')
    ap.add_argument('--num_points', type=int, default=0, help='턱당 점 수 (0이면 학습 설정, 없으면 2500)')
    ap.add_argument('--n_samples', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    import torch

    cfg_path = os.path.join(a.runs_dir, 'LOG', a.exp_name, 'bite_config.json')
    conf = json.load(open(cfg_path, encoding='utf-8')) if os.path.exists(cfg_path) else None
    inp = {k: conf['bite'][k] for k in INPUT_KEYS} if conf else dict(DEFAULT_INPUT)
    num_points = a.num_points or (conf['flags']['num_points'] if conf else 2500)
    ck_dir = os.path.join(a.runs_dir, 'saved_model', a.exp_name)
    ck = {'best': os.path.join(ck_dir, 'best.ckpt'), 'last': os.path.join(ck_dir, 'last.ckpt'),
          'pretrained': PRETRAINED}.get(a.ckpt, a.ckpt)
    model, _ = build_model(ck)
    model = model.cuda().eval()
    print(f'체크포인트: {ck}')

    split = pd.read_csv(inp['split_csv'], encoding='utf-8-sig')
    names = split.loc[split['split'] == a.subset, 'set'].tolist()
    if a.limit:
        names = names[:a.limit]
    out_dir = os.path.join(a.runs_dir, 'eval')
    os.makedirs(out_dir, exist_ok=True)
    summary = {'exp_name': a.exp_name, 'ckpt': ck, 'subset': a.subset, 'num_points': num_points,
               'n_samples': a.n_samples, 'seed': a.seed, 'input': inp}

    for variant in a.variants.split(','):
        torch.manual_seed(a.seed)
        extra = {}

        def predict_batch(pairs):
            Ts = predict_pairs(model, pairs, a.n_samples)           # [K][B]
            if a.n_samples > 1:
                sc = inp['scale_mm']
                for b, p in enumerate(pairs):
                    Tk = [np.asarray(Ts[k][b]) for k in range(a.n_samples)]
                    T_gt = p['transform'].astype(np.float64)
                    errs = [point_rmse_mm(p['src_points'], T, T_gt, sc) for T in Tk]
                    spread = [point_rmse_mm(p['src_points'], Tk[i], Tk[j], sc)
                              for i in range(len(Tk)) for j in range(i + 1, len(Tk))]
                    extra[p['set']] = {'rmse_best_mm': min(errs), 'best_k': int(np.argmin(errs)),
                                       'spread_mm': float(np.mean(spread))}
            return Ts[0]

        t0 = time.time()
        rows = evaluate_sets(names, predict_batch, inp, num_points, cut_prob=1.0 if variant == 'cut' else 0.0,
                             batch_size=a.batch_size)
        sec = (time.time() - t0) / max(len(rows), 1)
        for r in rows:
            r.update(extra.get(r['set'], {}))
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out_dir, f'{a.exp_name}_{a.subset}_{variant}.csv'), index=False, encoding='utf-8-sig')
        ok = [r for r in rows if not r.get('nan')]
        s = summarize(ok)
        s['n_nan'] = len(rows) - len(ok)
        s['sec_per_pair'] = sec
        if a.n_samples > 1:
            best = df['rmse_best_mm']
            s.update({'rmse_best_median': float(best.median()), 'rmse_best<2.0mm': float((best < 2).mean()),
                      'spread_median': float(df['spread_mm'].median())})
        summary[variant] = s
        print(f'[{variant}] ' + ', '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in s.items()))
    with open(os.path.join(out_dir, f'{a.exp_name}_{a.subset}_summary.json'), 'w', encoding='utf-8') as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()
