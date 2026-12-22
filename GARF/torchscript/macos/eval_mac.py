"""T-019 E005·E007: macOS `.pt`를 CPU 또는 MPS에서 val로 평가.

입력과 지표는 T-018 `eval_val.py`와 같다(`make_pairs`, `summarize`, `bitedata.metrics.evaluate_pair`).
다른 점은 시작 자세다. 장치마다 난수 생성기가 달라 내부 `torch.randn`을 쓰면 CPU와 MPS의 시작 자세가 달라진다.
그래서 세트마다 `torch.manual_seed(seed)` 뒤 CPU에서 `initial_poses(1)`을 뽑아 두 장치에 같은 값을 넣는다.
CPU에서는 이 값이 내부 난수 경로와 같다(T-018 `ts` CPU 실행과 같은 시작 자세).

  python GARF/torchscript/macos/eval_mac.py --pt <garf_ts_mac.pt> --device mps --tag mac_mps
  --record: 정규화·인코더·단계별 자세를 세트마다 npz로 저장(E005 단계별 비교용)
test는 쓰지 않는다.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from eval_val import STD_POINTS, make_pairs, summarize  # noqa: E402
from bitedata import SCALE_MM, SPLIT_CSV  # noqa: E402
from bitedata.metrics import evaluate_pair  # noqa: E402
from bitedata.poses import stored_in_pose  # noqa: E402
import pandas as pd  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OUT = os.path.join(REPO, 'GARF', 'runs', 'torchscript', 'macos', 't015_e006', 'e007_val')


def sync(dev):
    if dev.type == 'mps':
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pt', required=True)
    ap.add_argument('--device', required=True, choices=['cpu', 'mps'])
    ap.add_argument('--subset', default='val')
    ap.add_argument('--variants', default='full,cut')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--points_dir', default=STD_POINTS)
    ap.add_argument('--record', action='store_true')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--out_dir', default=os.path.abspath(OUT))
    a = ap.parse_args()
    assert a.subset != 'test', 'test 사용은 별도 승인 사항'
    if a.device == 'mps':
        assert torch.backends.mps.is_available(), 'MPS 사용 불가'
    torch._C._jit_set_texpr_fuser_enabled(False)
    os.makedirs(a.out_dir, exist_ok=True)
    rec_dir = os.path.join(a.out_dir, a.tag + '_rec')
    if a.record:
        os.makedirs(rec_dir, exist_ok=True)
    names = pd.read_csv(SPLIT_CSV, encoding='utf-8-sig').query('split == @a.subset')['set'].tolist()
    if a.limit:
        names = names[:a.limit]
    dev = torch.device(a.device)
    model = torch.jit.load(a.pt, map_location=dev)
    ref_init = cpu_initial(a.seed)
    torch.manual_seed(a.seed)
    assert torch.equal(ref_init, torch.jit.load(a.pt, map_location='cpu').initial_poses(1, torch.device('cpu'))), \
        'cpu_initial과 모델 initial_poses(CPU)가 다름'
    summary = {'model_sha256': __import__('weights').sha256(a.pt), 'model': os.path.abspath(a.pt), 'device': a.device, 'subset': a.subset, 'n_sets': len(names), 'seed': a.seed,
               'K': 1, 'osi': True, 'num_steps': 20, 'initial': 'manual_seed(seed) → initial_poses(1) on CPU',
               'points_dir': a.points_dir, 'torch': torch.__version__,
               'mps_fallback_env': os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '(unset)'),
               'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    for variant in a.variants.split(','):
        rows = []
        for i, (z, pair) in enumerate(make_pairs(names, a.points_dir, variant)):
            init = cpu_initial(a.seed)                       # 두 장치 같은 시작 자세
            f = lambda k, s=1.0: torch.as_tensor(pair[k].astype(np.float32) * np.float32(s)).to(dev)
            lp, ln, up, un = f('ref_points', SCALE_MM), f('ref_normals'), f('src_points', SCALE_MM), f('src_normals')
            sync(dev)
            t0 = time.perf_counter()
            with torch.inference_mode():
                if a.record:
                    xyz, nrm, scale, cen = model.normalize(lp, ln, up, un)
                    lat = model.encode(xyz, nrm, lp.shape[0], None)
                    x, poses, preds = model.sample(lat, xyz, nrm, scale, lp.shape[0], init.to(dev), 20, True, True)
                    Tm = model.to_matrix(x[:, 1], cen)
                else:
                    Tm = model(lp, ln, up, un, 1, 20, init.to(dev), True)
            sync(dev)
            sec = time.perf_counter() - t0
            Tm = Tm[0].cpu().numpy()
            if a.record:
                np.savez_compressed(os.path.join(rec_dir, f"{pair['set']}_{variant}.npz"), xyz=xyz.cpu().numpy(),
                                    scale=scale.cpu().numpy(), centers=cen.cpu().numpy().astype(np.float64),
                                    latent=lat.cpu().numpy(), poses=poses.cpu().numpy(), preds=preds.cpu().numpy(),
                                    init=init.numpy(), T_mm=Tm)
            T = Tm.copy()
            T[:3, 3] /= SCALE_MM
            row = {'set': pair['set'], 'variant': variant, 'sec': sec}
            if np.isfinite(T).all():
                row.update(evaluate_pair(stored_in_pose(z, pair, SCALE_MM), T, SCALE_MM))
                R = T[:3, :3]
                row['orth_err'] = float(np.abs(R @ R.T - np.eye(3)).max())
                row['det'] = float(np.linalg.det(R))
            else:
                row['rmse_mm'] = np.nan
            for k, v in enumerate(T.ravel()):
                row[f'p{k:02d}'] = v
            rows.append(row)
            if (i + 1) % 25 == 0:
                print(f'{a.tag} {variant} {i + 1}/{len(names)} {time.strftime("%H:%M:%S")}', flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(a.out_dir, f'{a.tag}_{variant}.csv'), index=False, encoding='utf-8-sig')
        s = summarize(df)
        s['orth_err_max'] = float(df['orth_err'].max())
        s['det_dev_max'] = float((df['det'] - 1).abs().max())
        summary[variant] = s
        print(f"{a.tag} {variant}: 중앙값 {s['rmse_median']:.3f} mm 평균 {s['rmse_mean']:.3f} p95 {s['rmse_p95']:.2f} "
              f"<2mm {100 * s['lt2']:.1f}% >5mm {s['n_gt5']} 뒤집힘 {s['n_flip_gt90']} NaN {s['n_nan']} "
              f"회전 {s['rot_median']:.2f}° {s['sec_per_set']:.2f}s/세트", flush=True)
    summary['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    json.dump(summary, open(os.path.join(a.out_dir, f'{a.tag}_summary.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)


def cpu_initial(seed):
    """garf_ts.GarfBite.initial_poses(1)과 같은 식을 CPU 생성기로 (seed 고정 후 호출)."""
    torch.manual_seed(seed)
    x = torch.randn(2, 7)
    q = torch.randn(2, 4)
    q = q / torch.linalg.vector_norm(q, 2.0, [-1], True)
    x[:, 3:] = torch.where(q[:, :1] < 0, -q, q)
    return x.unsqueeze(0)


if __name__ == '__main__':
    main()
