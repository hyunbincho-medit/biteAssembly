"""학습 전 확인 (garf 환경, 저장소 최상위에서):  python GARF/check_bite.py

1. 데이터 변환: 정답 자세로 조립하면 '중심 뺀 하악 입력 좌표'와 정확히 겹치는지, 정답 자세 → bitedata 변환이 T_gt와 같은지
2. 평가 경로: 정답을 돌려주는 예측 함수로 bitedata.monitor.evaluate_sets를 돌리면 오차가 0인지
3. 접촉 라벨: 라벨 1인 점이 정답 교합에서 상대 턱 입력 점과 실제로 가까운지
4. 모델: 공개 가중치가 빠짐없이 들어가는지, flash/SDPA 두 경로 결과가 같은지, 학습 손실이 계산되는지, 예측이 도는지
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from garf_common import (CONTACT_DIR, DEFAULT_INPUT, WEIGHTS_DIR, BiteGarfDataset, build_denoiser, build_frac_seg,  # noqa: E402
                         collate, load_contact, pair_to_sample, pose_to_T, predict_pairs, to_device)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from bitedata import POINTS_DIR, SPLIT_CSV  # noqa: E402
from bitedata.monitor import evaluate_sets  # noqa: E402
from bitedata.poses import apply, pose_rng, sample_pair  # noqa: E402

PUBLIC = os.path.join(WEIGHTS_DIR, 'GARF.ckpt')


def assemble(s):
    n = s['points_per_part']
    out = []
    for j, (a, b) in enumerate(((0, n[0]), (n[0], n[0] + n[1]))):
        q = s['quaternions'][j].astype(np.float64)
        R = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        out.append(s['pointclouds'][a:b].astype(np.float64) * s['scale'][j, 0] @ R.T + s['translations'][j])
    return out


def main():
    split = pd.read_csv(SPLIT_CSV, encoding='utf-8-sig')
    names = split.loc[split['split'] == 'val', 'set'].tolist()[:16]

    # 1. 데이터 변환
    e_asm, e_T = 0.0, 0.0
    pairs = []
    for name in names:
        pair = sample_pair(np.load(os.path.join(POINTS_DIR, name + '.npz')), pose_rng(name, 0), 2500)
        pair['set'] = name
        pairs.append(pair)
        s = pair_to_sample(pair)
        lo, up = assemble(s)
        cl = pair['ref_points'].astype(np.float64).mean(0)
        e_asm = max(e_asm, np.abs(lo - (pair['ref_points'] - cl)).max(),
                    np.abs(up - (apply(pair['transform'].astype(np.float64), pair['src_points']) - cl)).max())
        T = pose_to_T(np.r_[s['translations'][1], s['quaternions'][1]], *s['centers'])
        e_T = max(e_T, np.abs(T - pair['transform']).max())
        assert abs(np.abs(s['pointclouds'][:2500]).max() - 1) < 1e-6 and abs(np.abs(s['pointclouds'][2500:]).max() - 1) < 1e-6
    print(f'[1] 정답 조립 오차 최대 {e_asm * 50:.2e}mm, 정답 자세→변환 오차 최대 {e_T:.2e} (float32 반올림 수준이면 정상)')
    assert e_asm * 50 < 1e-3 and e_T < 1e-4

    # 2. 평가 경로 (정답을 넣으면 0)
    def gt_predict(ps):
        out = []
        for p in ps:
            s = pair_to_sample(p)
            out.append(pose_to_T(np.r_[s['translations'][1], s['quaternions'][1]], *s['centers']))
        return out
    rows = evaluate_sets(names, gt_predict, DEFAULT_INPUT, 2500, cut_prob=0.5)
    df = pd.DataFrame(rows)
    print(f'[2] 정답 예측: 회전 최대 {df.rot_err_deg.max():.2e}°, 이동 최대 {df.trans_err_mm.max():.2e}mm, '
          f'RMSE 최대 {df.rmse_mm.max():.2e}mm')
    assert df.rmse_mm.max() < 1e-2

    # 3. 접촉 라벨: 라벨 1인 하악 점에서 정답 자세로 옮긴 상악 입력 점까지 거리(mm)
    d_pos, d_neg, frac = [], [], []
    for p in pairs:
        cl_, cu_ = load_contact(p['set'], p, 2.0, CONTACT_DIR)
        up_in_ref = apply(p['transform'].astype(np.float64), p['src_points'])
        d, _ = cKDTree(up_in_ref).query(p['ref_points'])
        d_pos += list(d[cl_] * 50)
        d_neg += list(d[~cl_] * 50)
        frac.append(cl_.mean())
    print(f'[3] 접촉 라벨(2mm): 하악 1 비율 중앙값 {np.median(frac) * 100:.1f}%, 라벨 1 점의 거리 중앙값 {np.median(d_pos):.2f}mm, '
          f'라벨 0 점 {np.median(d_neg):.2f}mm (2,500점끼리라 8,192점 기준보다 큼)')
    assert np.median(d_pos) < np.median(d_neg)

    # 4. 모델
    torch.manual_seed(0)
    ds = BiteGarfDataset('train', 2500, contact_mm=2.0, limit=8)
    batch = to_device(collate([ds[i] for i in range(4)]), 'cuda')
    fs, _ = build_frac_seg(init_ckpt=PUBLIC)
    fs = fs.cuda().train()
    out = fs(batch)
    loss, met = fs.criteria(batch, out)
    print(f'[4a] 1단계(공개 인코더 그대로): dice 손실 {loss.item():.3f}, F1 {met["coarse_seg_f1"].item():.3f}')

    m_flash, _ = build_denoiser(feature_ckpt=None, init_ckpt=PUBLIC, use_flash_attn=True)
    m_sdpa, _ = build_denoiser(feature_ckpt=None, init_ckpt=PUBLIC, use_flash_attn=False)
    n_par = sum(p.numel() for p in m_flash.parameters())
    n_train = sum(p.numel() for p in m_flash.parameters() if p.requires_grad)
    print(f'[4b] 공개 가중치 GARF.ckpt 적재 (strict), 파라미터 {n_par / 1e6:.1f}M, 학습 대상 {n_train / 1e6:.1f}M (denoiser)')
    m_flash, m_sdpa = m_flash.cuda().train(), m_sdpa.cuda().eval()
    assert not m_flash.feature_extractor.training, '인코더가 eval로 남아 있어야 함'
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        lat = m_flash._extract_features(batch)
        pv = batch['points_per_part'] != 0
        x = torch.cat([batch['translations'][pv], batch['quaternions'][pv]], -1)
        ts = torch.full((len(x),), 500.0, device='cuda')
        kw = dict(x=x, timesteps=ts, latent=lat, part_valids=pv, scale=batch['scale'][pv], ref_part=batch['ref_part'][pv])
        m_flash.eval()
        a = m_flash.denoiser(**kw)['pred'].float()
        b = m_sdpa.denoiser(**kw)['pred'].float()
    print(f'[4c] flash vs SDPA 출력 차이 최대 {(a - b).abs().max().item():.2e} (출력 크기 {a.abs().max().item():.2f})')
    m_flash.train()
    with torch.autocast('cuda', dtype=torch.float16):
        od = m_flash(batch)
        ld, counted = m_flash._loss(batch, od)
    print('[4d] 학습 손실: ' + ', '.join(f'{k} {v.item():.4f}' for k, v in ld.items()) + f' (학습에 쓰는 항: {counted})')
    m_flash.eval()
    torch.manual_seed(0)
    Ts = predict_pairs(m_flash, pairs[:8], n_samples=2)
    same = np.abs(np.asarray(Ts[0]) - np.asarray(Ts[1])).max()
    print(f'[4e] 예측 2회 차이 최대 {same:.3f} (생성 모델이라 잡음마다 다름), 메모리 최대 {torch.cuda.max_memory_allocated() / 1e9:.1f}GB')
    print('모두 통과')


if __name__ == '__main__':
    main()
