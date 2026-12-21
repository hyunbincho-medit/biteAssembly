"""val 정확도 비교: 원본 GARF와 TorchScript 이식을 같은 입력·시작 잡음으로 평가합니다 (T-018 E006). test는 쓰지 않습니다.

  # 원본 (원본 환경 ~/envs/garf_ref): 세트마다 seed 0으로 한 쌍씩 (TorchScript와 같은 잡음·섞기 순서·voxel 격자)
  python GARF/torchscript/eval_val.py --backend orig --ckpt GARF/runs/saved_model/t015_e006/best_raw.ckpt --tag orig_b1
  # 원본, t015_eval.py와 같은 batch 16 생성(variant마다 seed 0 한 번) — 공식 val 기록 재현 확인
  python GARF/torchscript/eval_val.py --backend orig_batch --ckpt ... --tag orig_b16
  # 이식 (.pt, torch만 필요): mm 입력 forward
  python GARF/torchscript/eval_val.py --backend ts --pt GARF/runs/torchscript/t015_e006/garf_ts.pt --tag ts_cuda
결과: --out_dir/{tag}_{full|cut}.csv (세트별 지표와 예측 행렬, utf-8-sig), {tag}_summary.json

입력 자세는 bitedata.monitor.evaluate_sets와 같고(pose_rng(세트, 0), cut_prob 1/0), 지표는 bitedata.metrics.evaluate_pair(정답 위치의 저장 점 8,192개)입니다.
OSI 1회 + 본 추론 20단계, 답 1개.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GARF_DIR = os.path.dirname(HERE)
REPO = os.path.dirname(GARF_DIR)
sys.path.insert(0, REPO)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from bitedata import SCALE_MM, SPLIT_CSV  # noqa: E402
from bitedata.metrics import evaluate_pair  # noqa: E402
from bitedata.poses import pose_rng, sample_pair, stored_in_pose  # noqa: E402

LOCAL_POINTS = os.path.join(GARF_DIR, 'runs', 'torchscript', 'points_v1_local')
STD_POINTS = os.path.join(REPO, 'data', 'points', 'v1')


def summarize(df):
    ok = df[df['rmse_mm'].notna()]
    r = ok['rmse_mm']
    return {'n': int(len(df)), 'n_nan': int(len(df) - len(ok)), 'rmse_median': float(r.median()), 'rmse_mean': float(r.mean()),
            'rmse_p90': float(r.quantile(0.9)), 'rmse_p95': float(r.quantile(0.95)), 'lt1': float((r < 1).mean()),
            'lt2': float((r < 2).mean()), 'lt5': float((r < 5).mean()), 'n_gt5': int((r > 5).sum() + len(df) - len(ok)),
            'rot_median': float(ok['rot_err_deg'].median()), 'trans_median': float(ok['trans_err_mm'].median()),
            'n_flip_gt90': int((ok['rot_err_deg'] > 90).sum()), 'sec_per_set': float(df['sec'].mean())}


def make_pairs(names, points_dir, variant, num_points=2500):
    for name in names:
        z = np.load(os.path.join(points_dir, name + '.npz'))
        pair = sample_pair(z, pose_rng(name, 0), num_points, cut_prob=1.0 if variant == 'cut' else 0.0)
        pair['set'] = name
        yield z, pair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', required=True, choices=['orig', 'orig_batch', 'ts'])
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--pt', default='')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--subset', default='val')
    ap.add_argument('--variants', default='full,cut')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--points_dir', default=STD_POINTS if os.path.isdir(STD_POINTS) else LOCAL_POINTS)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--out_dir', default=os.path.join(GARF_DIR, 'runs', 'torchscript', 't015_e006', 'e006_val'))
    a = ap.parse_args()
    assert a.subset != 'test', 'test 사용은 별도 승인 사항'
    os.makedirs(a.out_dir, exist_ok=True)
    names = pd.read_csv(SPLIT_CSV, encoding='utf-8-sig').query('split == @a.subset')['set'].tolist()
    if a.limit:
        names = names[:a.limit]

    if a.backend.startswith('orig'):
        sys.path.insert(0, GARF_DIR)
        import garf_common as garf
        from eval_bite import load_model
        model, _ = load_model(a.ckpt, os.path.dirname(a.ckpt))
        model = model.cuda().eval()
        src = os.path.abspath(a.ckpt)
    else:
        torch._C._jit_set_texpr_fuser_enabled(False)
        model = torch.jit.load(a.pt, map_location=a.device)
        src = os.path.abspath(a.pt)
        dev = torch.device(a.device)

    summary = {'backend': a.backend, 'model': src, 'subset': a.subset, 'n_sets': len(names), 'seed': a.seed,
               'osi': True, 'num_steps': 20, 'K': 1, 'points_dir': a.points_dir, 'torch': torch.__version__,
               'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() and a.device == 'cuda' else 'cpu',
               'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    for variant in a.variants.split(','):
        rows = []
        items = list(make_pairs(names, a.points_dir, variant))
        if a.backend == 'orig_batch':
            torch.manual_seed(a.seed)                        # t015_eval.py와 같이 variant마다 한 번
            Ts, secs = [], []
            for i in range(0, len(items), a.batch_size):
                chunk = [p for _, p in items[i:i + a.batch_size]]
                t0 = time.time()
                Ts += garf.predict_pairs(model, chunk, 1, 20, True)[0]
                secs += [(time.time() - t0) / len(chunk)] * len(chunk)
        else:
            Ts, secs = [], []
            for _, pair in items:
                t0 = time.time()
                torch.manual_seed(a.seed)                    # 세트마다 seed 고정 → 원본·이식이 같은 시작 잡음·섞기 순서
                if a.backend == 'orig':
                    T = garf.predict_pairs(model, [pair], 1, 20, True)[0][0]
                else:
                    f = lambda k, s=1.0: torch.as_tensor(pair[k].astype(np.float32) * np.float32(s)).to(dev)
                    with torch.inference_mode():
                        Tm = model(f('ref_points', SCALE_MM), f('ref_normals'), f('src_points', SCALE_MM),
                                   f('src_normals'), 1, 20, None, True)[0].cpu().numpy()
                    T = Tm.copy()
                    T[:3, 3] /= SCALE_MM                     # mm → bitedata 입력 단위
                if a.device == 'cuda':
                    torch.cuda.synchronize()
                secs.append(time.time() - t0)
                Ts.append(T)
        for (z, pair), T, sec in zip(items, Ts, secs):
            T = np.asarray(T, np.float64)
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
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(a.out_dir, f'{a.tag}_{variant}.csv'), index=False, encoding='utf-8-sig')
        s = summarize(df)
        summary[variant] = s
        print(f"{a.tag} {variant}: 중앙값 {s['rmse_median']:.3f} mm 평균 {s['rmse_mean']:.3f} p95 {s['rmse_p95']:.2f} "
              f"<2mm {100 * s['lt2']:.1f}% >5mm {s['n_gt5']} 뒤집힘 {s['n_flip_gt90']} NaN {s['n_nan']} "
              f"회전 {s['rot_median']:.2f}° {s['sec_per_set']:.2f}s/세트", flush=True)
    summary['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    json.dump(summary, open(os.path.join(a.out_dir, f'{a.tag}_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False,
              indent=1)


if __name__ == '__main__':
    main()
