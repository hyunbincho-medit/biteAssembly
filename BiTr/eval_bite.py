"""학습한 BiTr 모델을 고정 자세의 검증/테스트 분할로 평가합니다 (bitedata.metrics 공통 지표, mm 단위).

실행:
  python BiTr/eval_bite.py --exp_name bite_n1024 --subset test            # best 체크포인트, full·cut 두 버전
  python BiTr/eval_bite.py --exp_name bite_n1024 --ckpt last --limit 20
결과: runs/eval/{exp}_{subset}_{variant}.csv (세트별), runs/eval/{exp}_{subset}_summary.json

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

import numpy as np

from bitr_common import RUNS_DIR, build_model, predict

import bite_dataset
from bitedata.metrics import evaluate_pair, summarize
from bitedata.poses import stored_in_pose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--subset', default='test')
    ap.add_argument('--variants', default='full,cut')
    ap.add_argument('--ckpt', default='best', help='best | last | 파일 경로')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    import torch
    from ModelNet40.data_utils import convert_to_graph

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
    import dgl
    import pandas as pd
    for variant in a.variants.split(','):
        cfg = dict(conf['bite'], cut_prob=1.0 if variant == 'cut' else 0.0, limit=a.limit)
        ds = bite_dataset.BitePairDataset(a.subset, num_points=FLAGS.num_points, return_normals=FLAGS.return_normals,
                                          fixed_pose=True, cfg=cfg)
        rows, t0 = [], time.time()
        for i in range(len(ds)):
            pair = ds.get_pair(i)
            g_ref, g_src = convert_to_graph(pair, k_neighbor=FLAGS.k_neighbor, use_knn=True, type='simple')
            with torch.no_grad():
                r, t = predict(model, dgl.batch([g_ref]), dgl.batch([g_src]), FLAGS)
            T = np.eye(4)
            T[:3, :3] = r[0].double().cpu().numpy()
            T[:3, 3] = t[0].double().cpu().numpy()
            row = {'set': pair['set'], 'variant': variant}
            z = np.load(os.path.join(ds.cfg['points_dir'], pair['set'] + '.npz'))
            row.update(evaluate_pair(stored_in_pose(z, pair, ds.cfg['scale_mm']), T, ds.cfg['scale_mm']))  # 저장된 점 전체로 지표
            rows.append(row)
        sec = (time.time() - t0) / max(len(ds), 1)
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'{a.exp_name}_{a.subset}_{variant}.csv'),
                                  index=False, encoding='utf-8-sig')
        s = summarize(rows)
        s['sec_per_pair'] = sec
        summary[variant] = s
        print(f'[{variant}] ' + ', '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in s.items()))
    with open(os.path.join(out_dir, f'{a.exp_name}_{a.subset}_summary.json'), 'w', encoding='utf-8') as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()
