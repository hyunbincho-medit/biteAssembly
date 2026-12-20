"""T-014 E007~ 옵션 점검 (CPU, 정답 사용 = 점검 전용).

anchor(none|lower) × canon(none|normal) 조합마다
 1) 학습 샘플: 입력 @ rots.T + trans = 목표, 하악 고정이면 하악 rots=I·trans=0·바닥 없음,
    canon=normal이면 입력 평균 법선이 하악 +y·상악 -y
 2) 추론 샘플 왕복: 정답 조립을 Kabsch로 맞춰 되돌린 T가 정답과 같음, 하악 고정이면 하악 토큰 목표 = 입력
결과: runs/check/options_check.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moca_bite as mb  # noqa: E402


def kabsch(x, y):
    cx, cy = x.mean(0), y.mean(0)
    U, _, Vt = np.linalg.svd((x - cx).T @ (y - cy))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cy - R @ cx


def main():
    import pandas as pd
    from bitedata import POINTS_DIR, SCALE_MM, SPLIT_CSV
    from bitedata.metrics import point_rmse_mm, rot_err_deg
    from bitedata.poses import pose_rng, sample_pair
    split = pd.read_csv(SPLIT_CSV, encoding='utf-8-sig')
    train = split.loc[split['split'] == 'train', 'set'].tolist()[:16]
    val = split.loc[split['split'] == 'val', 'set'].tolist()[:16]
    areas = mb.load_areas()
    rep = {}
    for anchor in ('none', 'lower'):
        for canon in ('none', 'normal'):
            mb.apply_flags({'anchor': anchor, 'canon': canon})
            key = f'anchor={anchor},canon={canon}'
            ds = mb.BiteMocaDataset(names=train)
            np.random.seed(0)
            inv, lower_id, cos_l, cos_u, floors = [], [], [], [], []
            for i in range(len(ds)):
                s = ds[i]
                ppp = s['points_per_part']
                o = 0
                for j in range(2):
                    x = s['pointclouds'][o:o + ppp[j]].astype(np.float64)
                    g = s['pointclouds_gt'][o:o + ppp[j]].astype(np.float64)
                    R, t = s['rotations'][j].astype(np.float64), s['translations'][j].astype(np.float64)
                    inv.append(np.abs(x @ R.T + t - g).max())
                    if j == mb.LOWER and anchor == 'lower':
                        lower_id.append(max(np.abs(R - np.eye(3)).max(), np.abs(t).max()))
                    o += ppp[j]
                nl = int(s['surface_points_per_part'][0]) if 'surface_points_per_part' in s else None
                sn = s['surface_normals'].astype(np.float64) if 'surface_normals' in s else None
                if sn is not None and nl:
                    m = [sn[:nl].mean(0), sn[nl:].mean(0)]
                    cos_l.append(m[0][1] / np.linalg.norm(m[0]))
                    cos_u.append(-m[1][1] / np.linalg.norm(m[1]))
                floors.append(np.asarray(s['support_floor_distance'])[:2].tolist())
            r = {'train_invariant_max': float(max(inv))}
            if lower_id:
                r['lower_identity_max'] = float(max(lower_id))
            if cos_l:
                r['input_meannormal_cos_lower_min'] = float(min(cos_l))
                r['input_meannormal_cos_upper_min'] = float(min(cos_u))
            r['floor_first'] = floors[0]
            rt, lgt = [], []
            for name in val:
                z = np.load(os.path.join(POINTS_DIR, name + '.npz'))
                p = sample_pair(z, pose_rng(name, 0), mb.N_SURF, cut_prob=0.0)
                smp, (A_l, A_u) = mb.build_infer_sample(p, mb.part_areas_m2(areas, name, p['ver']), SCALE_MM,
                                                        np.random.default_rng(0))
                nl = int(smp['points_per_part'][0])
                y = smp['pointclouds'].astype(np.float64)
                if anchor == 'lower':
                    lgt.append(np.abs(smp['pointclouds_gt'][:nl] - smp['pointclouds'][:nl]).max())
                T_gt = p['transform'].astype(np.float64)
                asm = y.copy()
                asm[nl:] = (np.c_[y[nl:], np.ones(len(y) - nl)] @ (A_l @ T_gt @ np.linalg.inv(A_u)).T)[:, :3]
                Rs, ts = [], []
                for sl in (slice(0, nl), slice(nl, None)):
                    R, t = kabsch(y[sl], asm[sl])
                    Rs.append(R)
                    ts.append(t)
                T = mb.relative_transform(Rs, ts, A_l, A_u)
                rt.append((point_rmse_mm(p['src_points'], T, T_gt, SCALE_MM), rot_err_deg(T[:3, :3], T_gt[:3, :3])))
            r['roundtrip_rmse_mm_max'] = float(max(e for e, _ in rt))
            r['roundtrip_rot_deg_max'] = float(max(d for _, d in rt))
            if lgt:
                r['infer_lower_gt_eq_input_max'] = float(max(lgt))
            rep[key] = r
            print(key, r, flush=True)
    mb.apply_flags({})
    out = os.path.join(mb.RUNS_DIR, 'check', 'options_check.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rep, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
