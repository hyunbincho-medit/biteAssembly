"""T-015-E010: 입력 회전 앙상블(TTA)로 답 K개 → 가운데 답(medoid) 고르기 → 합의 거리(신뢰도).

실행 (저장소 최상위에서, garf 환경):
  python GARF/t015_tta.py --exp_name t015_e006 --ckpt best_raw --subset val --out_name t015_e010_e006raw --K 10
결과: GARF/runs/t015/eval/{out_name}_{subset}/
  samples_{variant}.npz   names, Ts[N,K,4,4](입력 좌표 상악→하악), D[N,K,K](답끼리 거리 mm), rmse[N,K](참고용)
  pred_first_{variant}.csv  k=0 답 (t015_eval의 답 1개와 같은 입력·같은 잡음 순서)
  pred_m5_{variant}.csv     처음 5개 중 medoid
  pred_{variant}.csv        처음 K개 중 medoid (t015_post.py 후처리 대상)
  meta.json

- k=0: 입력 그대로, torch.manual_seed(--seed) 뒤 배치 순서대로 생성(t015_eval과 같음).
- k>=1: 턱마다 무작위 SO(3) 회전을 입력 점·법선에 적용해 생성한 뒤, 같은 회전으로 되돌려 원래 입력 좌표의 답으로 바꿉니다.
    x_l' = A_l x_l, x_u' = A_u x_u,  x_l' = T' x_u'  →  T = A_l^-1 T' A_u
  회전은 세트 이름과 k로 정해집니다(정답 미사용). 잡음 seed는 --seed + 1000·k.
- 답끼리 거리: k=0 입력의 상악 점(학습 점 수)을 두 답으로 옮긴 위치의 RMS 거리(mm).
  medoid = 다른 답과 거리 합이 가장 작은 답, 합의 거리 = medoid와 나머지 답의 평균 거리.
- 정답은 지표 계산(rmse 등)에만 씁니다. 답 고르기와 합의 거리는 정답 없이 계산합니다.
"""
import argparse
import json
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_bite import load_model  # noqa: E402
from garf_common import DEFAULT_INPUT, RUNS_DIR, predict_pairs  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from bitedata.metrics import evaluate_pair  # noqa: E402
from bitedata.monitor import INPUT_KEYS  # noqa: E402
from bitedata.poses import pose_rng, sample_pair, stored_in_pose  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

T015_DIR = os.path.join(RUNS_DIR, 't015')


def rot4(R):
    A = np.eye(4)
    A[:3, :3] = R
    return A


def tta_rot(name, k, seed):
    """세트 이름·k로 정해지는 두 턱의 회전 (k=0은 항등)."""
    if k == 0:
        return np.eye(3), np.eye(3)
    rng = np.random.default_rng([int(seed), zlib.crc32(name.encode('utf-8')), int(k)])
    return Rotation.random(2, random_state=rng).as_matrix()


def rotated(pair, Rl, Ru):
    q = dict(pair)
    q['ref_points'] = (pair['ref_points'].astype(np.float64) @ Rl.T).astype(np.float32)
    q['ref_normals'] = (pair['ref_normals'].astype(np.float64) @ Rl.T).astype(np.float32)
    q['src_points'] = (pair['src_points'].astype(np.float64) @ Ru.T).astype(np.float32)
    q['src_normals'] = (pair['src_normals'].astype(np.float64) @ Ru.T).astype(np.float32)
    return q


def pair_dist(Ts, xu, scale):
    """Ts[K,4,4], xu[n,3] (입력 단위) → D[K,K] mm."""
    P = np.einsum('kij,nj->kni', Ts[:, :3, :3], xu) + Ts[:, None, :3, 3]
    d = P[:, None] - P[None]
    return np.sqrt((d ** 2).sum(-1).mean(-1)) * scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--ckpt', default='best')
    ap.add_argument('--subset', default='val')
    ap.add_argument('--variants', default='full,cut')
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--num_steps', type=int, default=20)
    ap.add_argument('--osi', type=int, default=1)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rot_seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out_name', required=True)
    a = ap.parse_args()
    if a.subset == 'test':
        raise SystemExit('T-015 추가 실험은 val만 씁니다.')

    import torch

    cfg_path = os.path.join(a.runs_dir, 'LOG', a.exp_name, 'bite_config.json')
    conf = json.load(open(cfg_path, encoding='utf-8')) if os.path.exists(cfg_path) else None
    inp = {k: conf['bite'][k] for k in INPUT_KEYS} if conf else dict(DEFAULT_INPUT)
    num_points = conf['flags']['num_points'] if conf else 2500
    sc = inp['scale_mm']
    ck_dir = os.path.join(a.runs_dir, 'saved_model', a.exp_name)
    ckpt = os.path.join(ck_dir, 'best_raw.ckpt') if a.ckpt == 'best_raw' else a.ckpt
    model, ck = load_model(ckpt, ck_dir)
    model = model.cuda().eval()
    split = pd.read_csv(inp['split_csv'], encoding='utf-8-sig')
    names = split.loc[split['split'] == a.subset, 'set'].tolist()
    if a.limit:
        names = names[:a.limit]
    out = os.path.join(T015_DIR, 'eval', f'{a.out_name}_{a.subset}')
    os.makedirs(out, exist_ok=True)
    meta = {'exp_name': a.exp_name, 'ckpt': ck, 'subset': a.subset, 'n_sets': len(names), 'K': a.K,
            'num_steps': a.num_steps, 'osi': bool(a.osi), 'seed': a.seed, 'rot_seed': a.rot_seed, 'input': inp,
            'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    print(f'체크포인트 {ck}, {a.subset} {len(names)}세트, K={a.K}, 결과 {out}', flush=True)

    for variant in a.variants.split(','):
        cut_prob = 1.0 if variant == 'cut' else 0.0
        pairs, zs = [], []
        for name in names:
            z = np.load(os.path.join(inp['points_dir'], name + '.npz'))
            p = sample_pair(z, pose_rng(name, inp['pose_seed']), num_points, cut_prob=cut_prob, rot_mode=inp['rot_mode'],
                            max_deg=inp['max_deg'], trans_mm=inp['trans_mm'], scale=sc)
            p['set'] = name
            pairs.append(p)
            zs.append(z)
        N = len(names)
        Ts = np.full((N, a.K, 4, 4), np.nan)
        t0 = time.time()
        for k in range(a.K):
            torch.manual_seed(a.seed + 1000 * k)
            for i in range(0, N, a.batch_size):
                idx = range(i, min(i + a.batch_size, N))
                rots = [tta_rot(names[j], k, a.rot_seed) for j in idx]
                batch = [rotated(pairs[j], Rl, Ru) for j, (Rl, Ru) in zip(idx, rots)]
                Tk = predict_pairs(model, batch, 1, a.num_steps, bool(a.osi))[0]
                for j, (Rl, Ru), T in zip(idx, rots, Tk):
                    Ts[j, k] = rot4(Rl).T @ np.asarray(T, np.float64) @ rot4(Ru)
            print(f'  {variant} 답 {k + 1}/{a.K} ({time.time() - t0:.0f}s)', flush=True)
        gen_sec = (time.time() - t0) / N
        D = np.zeros((N, a.K, a.K))
        rmse = np.full((N, a.K), np.nan)
        recs = {'first': [], 'm5': [], 'mK': []}
        for j, (p, z) in enumerate(zip(pairs, zs)):
            ok = np.isfinite(Ts[j]).all(axis=(1, 2))
            D[j] = pair_dist(np.where(ok[:, None, None], Ts[j], np.eye(4)), p['src_points'].astype(np.float64), sc)
            D[j][~ok, :] = 1e3
            D[j][:, ~ok] = 1e3
            ev = stored_in_pose(z, p, sc)
            for k in range(a.K):
                if ok[k]:
                    rmse[j, k] = evaluate_pair(ev, Ts[j, k], sc)['rmse_mm']
            for tag, KK in (('first', 1), ('m5', min(5, a.K)), ('mK', a.K)):
                sub = D[j][:KK, :KK]
                m = int(np.argmin(sub.sum(1)))
                cons = float(np.delete(sub[m], m).mean()) if KK > 1 else 0.0
                T = Ts[j, m]
                row = {'set': p['set'], 'variant': variant, 'pick_k': m, 'consensus_mm': cons}
                if np.isfinite(T).all():
                    row.update(evaluate_pair(ev, T, sc))
                else:
                    row['nan'] = True
                for q, v in enumerate(T.ravel()):
                    row[f'p{q:02d}'] = v
                recs[tag].append(row)
        np.savez_compressed(os.path.join(out, f'samples_{variant}.npz'), names=np.array(names), Ts=Ts, D=D, rmse=rmse)
        for tag, fn in (('first', f'pred_first_{variant}.csv'), ('m5', f'pred_m5_{variant}.csv'),
                        ('mK', f'pred_{variant}.csv')):
            pd.DataFrame(recs[tag]).to_csv(os.path.join(out, fn), index=False, encoding='utf-8-sig')
        spread = np.array([np.delete(D[j], np.arange(a.K) * (a.K + 1)).mean() if a.K > 1 else 0 for j in range(N)])
        meta[f'gen_sec_per_set_{variant}'] = gen_sec
        meta[f'spread_median_{variant}'] = float(np.median(spread))
        for tag in recs:
            r = pd.DataFrame(recs[tag])['rmse_mm']
            meta[f'{tag}_{variant}'] = {'median': float(r.median()), 'mean': float(r.mean()), 'n_gt5': int((r > 5).sum())}
        meta[f'oracle_{variant}_ref_only'] = float(np.nanmedian(np.nanmin(rmse, 1)))
        print(f'  {variant}: 답 사이 거리 중앙값 {np.median(spread):.2f}mm, first {meta[f"first_{variant}"]}, '
              f'm5 {meta[f"m5_{variant}"]}, m{a.K} {meta[f"mK_{variant}"]}', flush=True)
    meta['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    json.dump(meta, open(os.path.join(out, 'meta.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1,
              default=str)


if __name__ == '__main__':
    main()
