"""학습한 BiTr 모델을 고정 자세의 검증/테스트 분할로 평가합니다 (bitedata.metrics 공통 지표, mm 단위).

실행:
  python BiTr/eval_bite.py --exp_name bite_n1024 --subset test            # best 체크포인트, full·cut 두 버전
  python BiTr/eval_bite.py --exp_name bite_n1024 --ckpt last --limit 20
결과: runs/eval/{exp}_{subset}_{variant}.csv (세트별 지표와 예측 행렬 p00..p15), runs/eval/{exp}_{subset}_summary.json
      3D 뷰어 '학습 결과' 모드에서 세트별 예측을 오차 큰 순으로 볼 수 있습니다.

- 입력 자세는 세트 이름 + pose_seed로 고정됩니다(모든 모델 공통). full과 cut은 같은 자세, 다른 점입니다.
- 지표는 저장된 8,192개 점 전체로 계산합니다(학습 점 수와 무관하게 모델끼리 비교 가능).
- ICP 미세 정합(upstream --icp finetune)은 쓰지 않습니다. 상악·하악은 겹치는 면이 아니라 맞닿는 면이라,
  ICP는 상악을 하악 표면 위로 끌어당겨 오히려 교합을 망가뜨립니다.
"""
import argparse
import json
import os
import time
from argparse import Namespace


from bitr_common import RUNS_DIR, build_model, make_predict_batch

import pandas as pd
from bitedata.metrics import summarize
from bitedata.monitor import INPUT_KEYS, evaluate_sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--subset', default='test')
    ap.add_argument('--variants', default='full,cut')
    ap.add_argument('--ckpt', default='best', help='best | last | 파일 경로')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--batch_size', type=int, default=8)
    a = ap.parse_args()

    import torch

    cfg_path = os.path.join(a.runs_dir, 'LOG', a.exp_name, 'bite_config.json')
    conf = json.load(open(cfg_path, encoding='utf-8'))
    FLAGS = Namespace(**conf['flags'])
    model = build_model(FLAGS).to('cuda')
    save_dir = FLAGS.save_dir
    ck = {'best': os.path.join(save_dir, f'{a.exp_name}_best.pt'),
          'last': os.path.join(save_dir, f'{a.exp_name}_last_.pt')}.get(a.ckpt, a.ckpt)
    state = torch.load(ck, map_location='cuda')
    model.load_state_dict(state.get('model_state_dict', state) if isinstance(state, dict) else state)
    print(f'체크포인트: {ck}')

    out_dir = os.path.join(a.runs_dir, 'eval')
    os.makedirs(out_dir, exist_ok=True)
    summary = {'exp_name': a.exp_name, 'ckpt': ck, 'subset': a.subset}
    split = pd.read_csv(conf['bite']['split_csv'], encoding='utf-8-sig')
    names = split.loc[split['split'] == a.subset, 'set'].tolist()
    if a.limit:
        names = names[:a.limit]
    cfg = {k: conf['bite'][k] for k in INPUT_KEYS}
    summary['input'] = cfg
    pb = make_predict_batch(model, FLAGS)
    for variant in a.variants.split(','):
        t0 = time.time()
        rows = evaluate_sets(names, pb, cfg, FLAGS.num_points, cut_prob=1.0 if variant == 'cut' else 0.0,
                             batch_size=a.batch_size)
        sec = (time.time() - t0) / max(len(rows), 1)
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'{a.exp_name}_{a.subset}_{variant}.csv'),
                                  index=False, encoding='utf-8-sig')
        ok = [r for r in rows if not r.get('nan')]
        s = summarize(ok)
        s['n_nan'] = len(rows) - len(ok)
        s['sec_per_pair'] = sec
        summary[variant] = s
        print(f'[{variant}] ' + ', '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in s.items()))
    with open(os.path.join(out_dir, f'{a.exp_name}_{a.subset}_summary.json'), 'w', encoding='utf-8') as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()
