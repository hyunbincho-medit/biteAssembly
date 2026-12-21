"""원본 기준(reference.py 결과)과 이식 모델(eager 또는 .pt)을 단계별로 비교합니다 (T-018 E004).

  python GARF/torchscript/compare.py --ref GARF/runs/torchscript/ref/X.npz --model GARF/runs/saved_model/.../last.ckpt
  python GARF/torchscript/compare.py --ref X.npz --model GARF/runs/torchscript/garf_ts.pt --device cpu
  python GARF/torchscript/compare.py --ref X_a.npz --ref2 X_b.npz           # 원본끼리 반복 편차

비교 항목(세트·버전마다): 섞기 순서 일치, 인코더 특징(latent) 상대 MAE, 같은 입력 자세에서 한 단계 예측 차이(teacher forcing),
자유 실행 자세 궤적 최대 차이, 최종 행렬 회전차(°)·이동차(mm)·상악 점 RMSE(mm), mm 입력 forward와 정규화 경로의 차이.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def rot_deg(Ra, Rb):
    """두 회전의 각도 차(°). 작은 각에서도 정확한 atan2(|skew|, (tr-1)/2)."""
    M = Ra @ Rb.T
    s = 0.5 * np.linalg.norm([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
    return float(np.degrees(np.arctan2(s, (np.trace(M) - 1) / 2)))


def T_mm(T_in):
    T = np.array(T_in, np.float64).copy()
    T[:3, 3] *= 50.0
    return T


def cases(z):
    keys = sorted({tuple(k.split('|')[:2]) for k in z.files if '|' in k})
    return keys


def load_model(path, device, half):
    if path.endswith('.pt'):
        m = torch.jit.load(path, map_location=device)
        return m, 'torchscript'
    from weights import load_ckpt
    m, _ = load_ckpt(path, half_attention=half)
    return m.to(device), 'eager'


def diff_T(Ta, Tb, pts_mm):
    d = (pts_mm @ (Ta[:3, :3] - Tb[:3, :3]).T + (Ta[:3, 3] - Tb[:3, 3]))
    return rot_deg(Ta[:3, :3], Tb[:3, :3]), float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])), \
        float(np.sqrt((d ** 2).sum(1).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True)
    ap.add_argument('--ref2', default='')
    ap.add_argument('--model', default='')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--half', type=int, default=1)
    ap.add_argument('--out', default='')
    ap.add_argument('--fuser', type=int, default=0, help='TorchScript TensorExpr 융합 (기본 끔: 첫 호출과 이후 호출의 수치가 같도록)')
    a = ap.parse_args()
    torch._C._jit_set_texpr_fuser_enabled(bool(a.fuser))
    z = np.load(a.ref)
    meta = json.loads(str(z['meta']))
    rows = []
    if a.ref2:
        z2 = np.load(a.ref2)
        for name, v in cases(z):
            g = lambda k, zz=z: zz[f'{name}|{v}|{k}']
            g2 = lambda k: z2[f'{name}|{v}|{k}']
            pts = g('src_points').astype(np.float64) * 50
            r, t, rm = diff_T(T_mm(g('T')), T_mm(g2('T')), pts)
            lat = np.abs(g('latent') - g2('latent')).mean() / np.abs(g('latent')).mean() if 'latent' in [k.split('|')[2] for k in z.files if k.startswith(f'{name}|{v}|')] else np.nan
            rows.append({'set': name, 'variant': v, 'latent_rel_mae': float(lat), 'traj_max': float(np.abs(g('poses') - g2('poses')).max()),
                         'rot_deg': r, 'trans_mm': t, 'pt_rmse_mm': rm})
    else:
        import garf_ts as G
        m, kind = load_model(a.model, a.device, bool(a.half))
        dev = torch.device(a.device)
        for name, v in cases(z):
            g = lambda k: z[f'{name}|{v}|{k}']
            tt = lambda k: torch.as_tensor(g(k)).to(dev)
            xyz, nrm, scale = tt('pointclouds'), tt('normals'), tt('scale')
            perms = torch.as_tensor(g('perms')).long()
            n_l = len(g('ref_points'))
            poses_ref, preds_ref = g('poses'), g('preds')
            S = len(poses_ref)
            osi = bool(meta['osi'])
            with torch.inference_mode():
                lat = m.encode(xyz, nrm, n_l, perms)
                se = G.nerf_embed(scale, 10)
                sig_list = ([G.inference_sigmas(1, dev)] if osi else []) + [G.inference_sigmas(meta['num_steps'], dev)]
                ts = torch.cat([s[:-1] for s in sig_list]) * 1000
                tf = torch.stack([m.denoiser(torch.as_tensor(poses_ref[i]).to(dev).reshape(1, 2, 7), ts[i], lat, xyz, nrm,
                                             se, n_l)[0] for i in range(S)]).cpu().numpy()
                init = torch.as_tensor(poses_ref[0]).to(dev).reshape(1, 2, 7)
                x, poses, preds = m.sample(lat, xyz, nrm, scale, n_l, init, meta['num_steps'], osi, True)
                cen = torch.as_tensor(g('centers') * 50.0).to(dev)
                T = m.to_matrix(x[:, 1], cen)[0].cpu().numpy()
                mm = lambda k: torch.as_tensor(g(k).astype(np.float32) * 50.0).to(dev)
                Tf = m.forward(mm('ref_points'), torch.as_tensor(g('ref_normals')).to(dev), mm('src_points'),
                               torch.as_tensor(g('src_normals')).to(dev), 1, meta['num_steps'], init, osi)[0].cpu().numpy()
            lat = lat.float().cpu().numpy()
            pts = g('src_points').astype(np.float64) * 50
            Tr = T_mm(g('T'))
            r, t, rm = diff_T(T, Tr, pts)
            rf, tf_, rmf = diff_T(Tf, T, pts)
            R = T[:3, :3]
            rows.append({'set': name, 'variant': v, 'perms_equal_default': bool((perms.numpy() == G_default()).all()),
                         'latent_rel_mae': float(np.abs(lat - g('latent')).mean() / np.abs(g('latent')).mean()) if f'{name}|{v}|latent' in z.files else np.nan,
                         'tf_pred_max': float(np.abs(tf[:, 1] - preds_ref[:, 1]).max()),
                         'tf_pred_med': float(np.median(np.abs(tf[:, 1] - preds_ref[:, 1]))),
                         'traj_max': float(np.abs(poses[:, 0].cpu().numpy() - poses_ref).max()),
                         'rot_deg': r, 'trans_mm': t, 'pt_rmse_mm': rm,
                         'mm_forward_rot_deg': rf, 'mm_forward_trans_mm': tf_,
                         'orth_err': float(np.abs(R @ R.T - np.eye(3)).max()), 'det': float(np.linalg.det(R)),
                         'finite': bool(np.isfinite(T).all())})
    import pandas as pd
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(df.to_string(index=False, float_format=lambda x: f'{x:.5f}'))
    num = df.select_dtypes('number')
    print('중앙값\n' + num.median().to_string(float_format=lambda x: f'{x:.5f}'))
    print('최댓값\n' + num.max().to_string(float_format=lambda x: f'{x:.5f}'))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        df.to_csv(a.out, index=False, encoding='utf-8-sig')


def G_default():
    from weights import default_perms
    return default_perms(0).numpy()


if __name__ == '__main__':
    main()
