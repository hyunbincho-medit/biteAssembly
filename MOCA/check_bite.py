"""T-014-E001 학습 전 점검 (MOCA + 대체 인코더).

1. 가중치: MOCA_base.ckpt 적재 범위(인코더 외 전부), 0으로 둔 특징 열, RPF PTv3 인코더 strict 적재
2. PTv3 출력이 입력 점 순서를 유지하는지 (토큰 특징을 번호로 모으기 때문에 필요)
3. 학습 샘플: gt == 입력 @ R.T + t (토큰·표면), 토큰 == 표면[토큰 번호], 토큰 수·하한 도달률, s, 바닥, 구조 라벨 양성률
4. 변환: 정답 조립을 넣으면 예측 = 정답(왕복 오차 mm), 조립 전체에 같은 강체변환을 줘도 결과 불변
5. 정답 비노출: 같은 잡음 seed에서 정답(transform, pointclouds_gt)을 바꿔도 예측이 같음
6. 시간·메모리: 배치별 학습 step(순전파+역전파)과 추론

실행 (레포 루트, moca 환경): python MOCA/check_bite.py [--n 16] [--out MOCA/runs/check/e001_check.json]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moca_bite as mb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=16, help='검사할 val 세트 수')
    ap.add_argument('--out', default=os.path.join(mb.RUNS_DIR, 'check', 'e001_check.json'))
    ap.add_argument('--bench_batches', default='16,32,64,96')
    a = ap.parse_args()

    import pandas as pd
    import torch
    from bitedata import POINTS_DIR, SCALE_MM, SPLIT_CSV
    from bitedata.poses import pose_rng, sample_pair
    from moca.procrustes import fit_transformations
    rep = {}
    torch.manual_seed(0)
    np.random.seed(0)

    # 1. 가중치
    t0 = time.time()
    model, cfg, info = mb.build_model('moca')
    model = model.cuda().eval()
    rep['weights'] = info
    rep['weights']['n_params_flow_heads'] = sum(p.numel() for n, p in model.named_parameters() if not n.startswith('feature_extractor.'))
    rep['weights']['n_params_encoder'] = sum(p.numel() for p in model.feature_extractor.parameters())
    rep['weights']['encoder_trainable'] = any(p.requires_grad for p in model.feature_extractor.parameters())
    rep['weights']['build_sec'] = time.time() - t0
    print('[1] 가중치', rep['weights'])

    areas = mb.load_areas()
    split = pd.read_csv(SPLIT_CSV, encoding='utf-8-sig')
    val = split.loc[split['split'] == 'val', 'set'].tolist()[:a.n]

    # 토큰 예산 분포 (전체 세트 × 턱 × 버전)
    cols = [c for c in areas.columns if c.endswith('_area_mm2')]
    k_all = mb.token_budget(areas[cols].values.ravel() * 1e-6)
    rep['tokens'] = {'area_mm2_median': float(np.median(areas[cols].values)), 'area_mm2_min': float(areas[cols].values.min()),
                     'area_mm2_max': float(areas[cols].values.max()), 'k_min': int(k_all.min()), 'k_max': int(k_all.max()),
                     'frac_at_min': float((k_all == mb.MIN_TOKENS).mean()), 'frac_at_max': float((k_all == mb.MAX_TOKENS).mean()),
                     'raw_k_median': float(np.median(areas[cols].values.ravel() * 1e-6 * mb.LATENTS_PER_M2))}
    print('[토큰]', rep['tokens'])

    # 2. PTv3 순서
    ds = mb.BiteMocaDataset('train', limit=8)
    stc = {}
    collate = mb.make_collate(stc)
    batch = collate([ds[i] for i in range(4)])
    with torch.no_grad():
        sp = batch['surface_points'].cuda().float()
        B, S, _ = sp.shape
        spp = batch['surface_points_per_part'].cuda().long()
        r = sp.norm(dim=-1).amax(dim=1)
        coord = (sp / r.view(B, 1, 1)).reshape(-1, 3)
        valid = spp > 0
        off = torch.cumsum(spp[valid], 0)
        with torch.autocast('cuda', dtype=torch.float16):
            _, point = model.feature_extractor.backbone({
                'coord': coord, 'offset': off, 'offset_level1': off,
                'offset_level0': torch.arange(1, B + 1, device='cuda') * S,
                'feat': torch.cat([coord, batch['surface_normals'].cuda().float().reshape(-1, 3)], -1),
                'grid_size': torch.tensor(model.feature_extractor.grid_size, device='cuda')})
        rep['ptv3_order_max_abs'] = float((point['coord'].float() - coord).abs().max())
        rep['ptv3_feat_shape'] = list(point['feat'].shape)
        f = point['feat'].float()
        rep['ptv3_feat_stats'] = {'mean': float(f.mean()), 'std': float(f.std()), 'abs_max': float(f.abs().max())}
    print('[2] PTv3 순서 최대 차', rep['ptv3_order_max_abs'], rep['ptv3_feat_shape'], rep['ptv3_feat_stats'])

    # 3. 학습 샘플 불변식
    errs, tok_errs, ks, ss, floors = [], [], [], [], []
    for i in range(len(ds)):
        s = ds[i]
        ppp = s['points_per_part']
        off = np.concatenate([[0], np.cumsum(ppp)])
        soff = np.concatenate([[0], np.cumsum(s['surface_points_per_part'])])
        for j in range(2):
            R, t = s['rotations'][j], s['translations'][j]
            pin, pgt = s['pointclouds'][off[j]:off[j + 1]], s['pointclouds_gt'][off[j]:off[j + 1]]
            errs.append(np.abs(pin @ R.T + t - pgt).max())
        tok_errs.append(np.abs(s['surface_points'][s['token_surface_indices']] - s['pointclouds']).max())
        ks.append(ppp.tolist())
        ss.append(float(s['scales']))
        floors.append(s['support_floor_distance'].tolist())
    rep['train_sample'] = {'gt_invariant_max': float(max(errs)), 'token_surface_max': float(max(tok_errs)),
                           'tokens_per_part': ks[:4], 's_m_range': [min(ss), max(ss)], 'floor_dist_first': floors[:3]}
    stc.update({'target_source': 'token_radius', 'radius_factor': 1.0,
                'unified_preparation': {'prior_std': 0.5, 'timestep_sampling': 'u_shaped', 'clamp_anchor': False,
                                        'emit_point_indices': True}})
    b2 = collate([ds[i] for i in range(8)])
    rep['train_sample']['contact_pos_rate'] = float(b2['unified_structural_contact_region_target'].mean())
    adj = b2['unified_structural_adjacency_target']
    rep['train_sample']['adj_lower_upper'] = float(adj[:, 0, 1].mean())
    rep['train_sample']['adj_lower_floor'] = float(adj[:, 0, 2].mean())
    rep['train_sample']['adj_upper_floor'] = float(adj[:, 1, 2].mean())
    rep['train_sample']['same_object_valid'] = int(b2['unified_structural_same_object_valid_mask'].sum())
    print('[3] 학습 샘플', rep['train_sample'])

    # 4. 변환 왕복과 공통 강체변환
    rt, rigid = [], []
    pairs = []
    for name in val:
        z = np.load(os.path.join(POINTS_DIR, name + '.npz'))
        p = sample_pair(z, pose_rng(name, 0), mb.N_SURF, cut_prob=0.0)
        p['set'] = name
        pairs.append(p)
        rng = np.random.default_rng(0)
        smp, (A_l, A_u) = mb.build_infer_sample(p, mb.part_areas_m2(areas, name, p['ver']), SCALE_MM, rng)
        n_l = int(smp['points_per_part'][0])
        y = smp['pointclouds'].astype(np.float64)
        T_gt = p['transform'].astype(np.float64)
        asm = y.copy()
        yu = np.c_[y[n_l:], np.ones(len(y) - n_l)]
        asm[n_l:] = (yu @ (A_l @ T_gt @ np.linalg.inv(A_u)).T)[:, :3]
        from scipy.spatial.transform import Rotation
        G = Rotation.random(random_state=1).as_matrix()
        for tag, target in (('rt', asm), ('rigid', asm @ G.T + np.array([0.3, -0.2, 0.5]))):
            R, t = fit_transformations(torch.from_numpy(y).float()[None], torch.from_numpy(target).float()[None],
                                       torch.from_numpy(smp['points_per_part'])[None])
            T = mb.relative_transform(R[0].double().numpy(), t[0].double().numpy(), A_l, A_u)
            from bitedata.metrics import point_rmse_mm, rot_err_deg
            e = point_rmse_mm(p['src_points'], T, T_gt, SCALE_MM)
            (rt if tag == 'rt' else rigid).append((e, rot_err_deg(T[:3, :3], T_gt[:3, :3])))
    rep['roundtrip_rmse_mm_max'] = float(max(e for e, _ in rt))
    rep['roundtrip_rot_deg_max'] = float(max(r for _, r in rt))
    rep['common_rigid_rmse_mm_max'] = float(max(e for e, _ in rigid))
    print('[4] 왕복 RMSE 최대', rep['roundtrip_rmse_mm_max'], 'mm, 공통 강체', rep['common_rigid_rmse_mm_max'], 'mm')

    # 5. 정답 비노출
    model.inference_sampling_steps = 10

    def run(ps, gt_noise=False):
        batch, As = mb.pairs_to_batch(ps, areas, SCALE_MM)
        if gt_noise:
            for k in ('pointclouds_gt', 'pointclouds_normals_gt', 'rotations', 'translations'):
                batch[k] = torch.randn_like(batch[k].float())
        torch.manual_seed(123)
        with torch.autocast('cuda', dtype=torch.float16):
            return model._sample_all_parts_rectified_flow(batch).float().cpu()
    import copy
    ps2 = copy.deepcopy(pairs[:8])
    for p in ps2:
        p['transform'] = np.random.default_rng(5).normal(size=(4, 4)).astype(np.float32)
    x1 = run(pairs[:8])
    x2 = run(ps2, gt_noise=True)
    rep['gt_independence_max_abs'] = float((x1 - x2).abs().max())
    print('[5] 정답 바꿔도 예측 차', rep['gt_independence_max_abs'])

    # 6. 시간·메모리
    bench = {}
    model.train()
    model._freeze_encoder()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    dsb = mb.BiteMocaDataset('train', limit=128)
    for bs in [int(x) for x in a.bench_batches.split(',')]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            times = []
            for it in range(4):
                b = collate([dsb[(it * bs + i) % len(dsb)] for i in range(bs)])
                b = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in b.items()}
                torch.cuda.synchronize()
                t1 = time.time()
                with torch.autocast('cuda', dtype=torch.float16):
                    out = model(b)
                    loss = model.loss(out)['loss']
                opt.zero_grad()
                loss.backward()
                opt.step()
                torch.cuda.synchronize()
                times.append(time.time() - t1)
            bench[bs] = {'sec_per_step': float(np.median(times[1:])), 'peak_gb': torch.cuda.max_memory_allocated() / 2 ** 30,
                         'tokens': int(b['pointclouds'].shape[0]), 'loss': float(loss)}
        except torch.cuda.OutOfMemoryError:
            bench[bs] = 'OOM'
        print('[6] batch', bs, bench[bs])
    model.eval()
    for steps in (10, 50):
        torch.cuda.synchronize()
        t1 = time.time()
        mb.predict_pairs(model, pairs[:16], areas, SCALE_MM, steps=steps)
        torch.cuda.synchronize()
        bench[f'infer_{steps}steps_sec_per_pair'] = (time.time() - t1) / 16
    rep['bench'] = bench
    print('[6] 추론', {k: v for k, v in bench.items() if str(k).startswith('infer')})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
    print('저장', a.out)


if __name__ == '__main__':
    main()
