"""TorchScript(.pt)만으로 고정 자세 test/val 평가 (원본 RPF eval_bite.py와 같은 입력·지표).

  python RPF/torchscript/eval_ts.py --pt RPF/runs/torchscript/rpf_bite.pt --subset test

.pt만 불러 씁니다(원본 RPF 코드·spconv 불필요). 결과: RPF/runs/eval/ts_{subset}_{full|cut}.csv, ts_{subset}_summary.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO_ROOT)
from bitedata import POINTS_DIR, SPLIT_CSV, SCALE_MM  # noqa: E402
from bitedata.metrics import summarize  # noqa: E402
from bitedata.monitor import evaluate_sets  # noqa: E402

INPUT = {'points_dir': POINTS_DIR, 'split_csv': SPLIT_CSV, 'rot_mode': 'so3', 'max_deg': 15.0,
         'trans_mm': 10.0, 'scale_mm': SCALE_MM, 'pose_seed': 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pt', default=os.path.join(REPO_ROOT, 'RPF', 'runs', 'torchscript', 'rpf_bite.pt'))
    ap.add_argument('--subset', default='test')
    ap.add_argument('--variants', default='full,cut')
    ap.add_argument('--num_points', type=int, default=2500)
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='ts')
    a = ap.parse_args()

    model = torch.jit.load(a.pt, map_location='cuda').eval()
    times = []

    def predict_batch(pairs):
        out = []
        for p in pairs:
            t = lambda v: torch.as_tensor(v, dtype=torch.float32, device='cuda')
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                T = model(t(p['ref_points'] * SCALE_MM), t(p['ref_normals']), t(p['src_points'] * SCALE_MM),
                          t(p['src_normals']), 1, a.steps, None)[0]
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            T = T.cpu().numpy().copy()
            T[:3, 3] /= SCALE_MM                  # mm → 입력 단위
            out.append(T)
        return out

    split = pd.read_csv(SPLIT_CSV, encoding='utf-8-sig')
    names = split.loc[split['split'] == a.subset, 'set'].tolist()
    if a.limit:
        names = names[:a.limit]
    out_dir = os.path.join(REPO_ROOT, 'RPF', 'runs', 'eval')
    os.makedirs(out_dir, exist_ok=True)
    summary = {'pt': a.pt, 'subset': a.subset, 'steps': a.steps, 'seed': a.seed}
    for variant in a.variants.split(','):
        torch.manual_seed(a.seed)
        times.clear()
        torch.cuda.reset_peak_memory_stats()
        rows = evaluate_sets(names, predict_batch, INPUT, a.num_points, cut_prob=1.0 if variant == 'cut' else 0.0,
                             batch_size=8)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out_dir, f'{a.tag}_{a.subset}_{variant}.csv'), index=False, encoding='utf-8-sig')
        ok = [r for r in rows if not r.get('nan')]
        s = summarize(ok)
        s['n_nan'] = len(rows) - len(ok)
        s['sec_per_pair_median'] = float(np.median(times[3:] if len(times) > 3 else times))
        s['gpu_peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
        summary[variant] = s
        print(f'[{variant}] ' + ', '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in s.items()), flush=True)
    with open(os.path.join(out_dir, f'{a.tag}_{a.subset}_summary.json'), 'w', encoding='utf-8') as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()
