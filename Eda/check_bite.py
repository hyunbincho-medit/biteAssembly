"""T-013-E001 학습 전 점검. 학습은 하지 않습니다(과적합 검사는 train_bite.py --limit).

실행 (저장소 최상위에서, eda 환경):
  python Eda/check_bite.py --out Eda/runs/check/e001.json

점검 항목
1. weights  : 공개 가중치 5종의 SHA-256, 저장 키, EMA 여부, 키·형상 점검 적재, 남는 모듈이 초기값인지, 파라미터 수
2. coords   : GT 변환 A로 조립하면 GT 점(mm)과 일치하는지, A → bitedata 변환이 정답 T_gt와 같은지 (train·val)
3. sigma    : upstream get_data_std와 같은 식으로 우리 데이터의 조각 이동 표준편차 (학습 noise_sigma 후보)
4. gt_leak  : GT(N_ref, N_src, transform)를 무작위로 바꿔도 예측이 같은지 (입력에 정답이 새지 않는지). 같은 입력 반복을 대조로 둠
5. equiv    : 입력 턱을 각각 다시 회전하고 초기 잡음을 맞추면 예측 상대 자세가 일관되는지 (float32·fp16)
6. zeroshot : 공개 가중치 그대로 val 앞쪽 --zs_n세트(full) 성능 (생성 10단계 Euler, 잡음 0)
7. memory   : 학습 1 step의 시간과 최대 GPU 메모리 (배치·점 수별)
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eda_common import (DEFAULT_INPUT, PUBLIC, BiteEdaDataset, Eda, build_args, build_model, init_noise,  # noqa: E402
                        load_checked, make_collate, piece_transforms, predict_pairs, public_path, strip_module,
                        to_bite_T, to_device)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from bitedata import SCALE_MM  # noqa: E402
from bitedata.metrics import point_rmse_mm, rot_err_deg, trans_err_mm  # noqa: E402
from bitedata.monitor import evaluate_sets  # noqa: E402
from bitedata.poses import pose_rng, sample_pair  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sets_of(subset):
    split = pd.read_csv(DEFAULT_INPUT['split_csv'], encoding='utf-8-sig')
    return split.loc[split['split'] == subset, 'set'].tolist()


def load_pair(name, rng, num_points, cut_prob=0.0):
    c = DEFAULT_INPUT
    z = np.load(os.path.join(c['points_dir'], name + '.npz'))
    p = sample_pair(z, rng, num_points, cut_prob=cut_prob, rot_mode=c['rot_mode'], max_deg=c['max_deg'],
                    trans_mm=c['trans_mm'], scale=c['scale_mm'])
    p['set'] = name
    return p, z


def check_weights():
    out = {}
    args = build_args()
    for name in PUBLIC:
        path = public_path(name)
        ck = torch.load(path, map_location='cpu')
        model = Eda(args)
        sd = strip_module(ck['model_state_dict'])
        n_extra = load_checked(model, sd)            # 빠진 키·형상 불일치 없음을 확인
        cur = model.state_dict()
        extra = [k for k in sd if k not in cur]
        ln = [k for k in extra if k.endswith(('normal.weight', 'normal.bias'))]
        ln_init = all(bool(torch.all(sd[k] == (1 if k.endswith('weight') else 0))) for k in ln)
        used_ln = [k for k in cur if k.endswith('normal.weight')]
        used_changed = any(not bool(torch.all(sd[k] == 1)) for k in used_ln)
        opt = ck.get('optimizer_state_dict', {})
        out[name] = {'path': os.path.relpath(path), 'sha256': sha256(path), 'bytes': os.path.getsize(path),
                     'keys': sorted(ck.keys()), 'epoch': ck.get('epoch'), 'noise_sigma': ck.get('noise_sigma'),
                     'has_ema': 'ema_state_dict' in ck, 'load': 'checked (missing 0, shape mismatch 0)',
                     'extra_keys': n_extra, 'extra_numel': int(sum(sd[k].numel() for k in extra)),
                     'extra_prefixes': sorted({'.'.join(k.split('.')[:2]) for k in extra}),
                     'extra_layernorm_at_init': ln_init, 'used_layernorm_changed': used_changed,
                     'optimizer_states': len(opt.get('state', {})),
                     'optimizer_params': sum(len(g['params']) for g in opt.get('param_groups', [])),
                     'n_param': int(sum(p.numel() for p in model.parameters()))}
        if 'ema_state_dict' in ck:
            e = ck['ema_state_dict']
            out[name]['ema'] = {'decay': e.get('decay'), 'num_updates': e.get('num_updates')}
        print(f'[weights] {name}: {out[name]["sha256"][:16]} ema={out[name]["has_ema"]} params={out[name]["n_param"]}')
    return out


def check_coords(n=32, num_points=5000):
    rows = []
    for subset in ('train', 'val'):
        for name in sets_of(subset)[:n]:
            for cut in (0.0, 1.0):
                rng = pose_rng(name, 0) if subset == 'val' else np.random.default_rng(len(rows))
                p, z = load_pair(name, rng, num_points, cut)
                A, m = piece_transforms(p)
                T = to_bite_T(A, m)
                T_gt = p['transform'].astype(np.float64)
                ver = p['ver']
                gtL = z[f'lower_{ver}_p'][p['ref_idx']]
                gtU = z[f'upper_{ver}_p'][p['src_idx']]
                asm = []
                for j, pts in enumerate((p['ref_points'], p['src_points'])):
                    x = np.asarray(pts, np.float64) - m[j]
                    asm.append((x @ A[j, :3, :3].T + A[j, :3, 3]) * SCALE_MM)
                offL, offU = (gtL - asm[0]).mean(0), (gtU - asm[1]).mean(0)
                rows.append({'subset': subset, 'set': name, 'ver': ver,
                             'rot_deg': rot_err_deg(T[:3, :3], T_gt[:3, :3]), 'trans_mm': trans_err_mm(T, T_gt),
                             'rmse_mm': point_rmse_mm(p['src_points'], T, T_gt),
                             'asm_res_mm': float(max(np.abs(gtL - asm[0] - offL).max(), np.abs(gtU - asm[1] - offU).max())),
                             'offset_diff_mm': float(np.abs(offL - offU).max())})
    df = pd.DataFrame(rows)
    out = {k: float(df[k].max()) for k in ('rot_deg', 'trans_mm', 'rmse_mm', 'asm_res_mm', 'offset_diff_mm')}
    out['n'] = len(df)
    print(f'[coords] 최대 오차 {out}')
    return out


def check_sigma(num_points=2048):
    """upstream util.get_data_std: sqrt(mean(t^2)), t = 평균을 뺀 조각 이동(모델 단위)."""
    out = {}
    names = sets_of('train')
    for ver, cut in (('full', 0.0), ('cut', 1.0)):
        sq, n, sep = 0.0, 0, []
        for i, name in enumerate(names):
            p, _ = load_pair(name, np.random.default_rng(i), num_points, cut)
            A, _ = piece_transforms(p)
            t = A[:, :3, 3]
            sq += float((t ** 2).sum())
            n += t.size
            sep.append(np.linalg.norm(t[0] - t[1]) * SCALE_MM)
        out[ver] = {'std': (sq / n) ** 0.5, 'center_dist_mm_median': float(np.median(sep)),
                    'center_dist_mm_p95': float(np.percentile(sep, 95))}
    out['all'] = float(((out['full']['std'] ** 2 + out['cut']['std'] ** 2) / 2) ** 0.5)
    print(f'[sigma] {out}')
    return out


def check_gt_leak(model, args, n=8, num_points=5000):
    pairs = [load_pair(name, pose_rng(name, 0), num_points)[0] for name in sets_of('val')[:n]]
    T1 = predict_pairs(model, pairs, args, steps=5, seed=0)[0]
    rng = np.random.default_rng(123)
    bad = []
    for p in pairs:
        q = dict(p)
        for k in ('N_ref', 'N_src'):
            M = np.eye(4)
            M[:3, :3] = Rotation.random(random_state=rng).as_matrix()
            M[:3, 3] = rng.normal(size=3)
            q[k] = M
        q['transform'] = np.eye(4, dtype=np.float32)
        bad.append(q)
    T2 = predict_pairs(model, bad, args, steps=5, seed=0)[0]
    T0 = predict_pairs(model, pairs, args, steps=5, seed=0)[0]       # 대조: 같은 입력 반복 (GPU 비결정성 크기)
    out = {'n': n}
    for tag, Tb in (('gt_changed', T2), ('repeat_same', T0)):
        out[f'{tag}_max_abs'] = float(max(np.abs(np.asarray(a) - np.asarray(b)).max() for a, b in zip(T1, Tb)))
        out[f'{tag}_rmse_mm_max'] = float(max(point_rmse_mm(p['src_points'], np.asarray(b), np.asarray(a))
                                              for p, a, b in zip(pairs, T1, Tb)))
    # float32 + 결정적 경로로 한 번 더: 차이가 0이면 GT 누수 없음
    T1f = predict_pairs(model, pairs, args, steps=5, seed=0, use_amp=False)[0]
    T2f = predict_pairs(model, bad, args, steps=5, seed=0, use_amp=False)[0]
    T0f = predict_pairs(model, pairs, args, steps=5, seed=0, use_amp=False)[0]
    for tag, Tb in (('fp32_gt_changed', T2f), ('fp32_repeat_same', T0f)):
        out[f'{tag}_rmse_mm_max'] = float(max(point_rmse_mm(p['src_points'], np.asarray(b), np.asarray(a))
                                              for p, a, b in zip(pairs, T1f, Tb)))
    print(f'[gt_leak] {out}')
    return out


def check_equiv(model, args, n=8, num_points=5000, use_amp=False):
    """턱 j 입력을 Q_j(회전+이동)로 다시 옮기고 g0_j' = g0_j · R_j⁻¹ 로 맞추면 T' = Q_L T Q_U⁻¹ 이어야 합니다."""
    names = sets_of('val')[:n]
    pairs = [load_pair(name, pose_rng(name, 0), num_points)[0] for name in names]
    g0 = init_noise(names, 0, 0, 0.1, True)
    T1 = predict_pairs(model, pairs, args, steps=5, g0=g0, use_amp=use_amp)[0]
    rng = np.random.default_rng(7)
    pairs2, Qs, g02 = [], [], g0.clone().double()
    for i, p in enumerate(pairs):
        q, Q = dict(p), []
        for j, (kp, kn) in enumerate((('ref_points', 'ref_normals'), ('src_points', 'src_normals'))):
            R = Rotation.random(random_state=rng).as_matrix()
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = R, rng.uniform(-0.3, 0.3, 3)
            q[kp] = (np.asarray(p[kp], np.float64) @ R.T + M[:3, 3]).astype(np.float32)
            q[kn] = (np.asarray(p[kn], np.float64) @ R.T).astype(np.float32)
            Rinv = np.eye(4)
            Rinv[:3, :3] = R.T
            g02[2 * i + j] = g02[2 * i + j] @ torch.tensor(Rinv)
            Q.append(M)
        pairs2.append(q)
        Qs.append(Q)
    T2 = predict_pairs(model, pairs2, args, steps=5, g0=g02, use_amp=use_amp)[0]
    errs = []
    for p, q, Q, a, b in zip(pairs, pairs2, Qs, T1, T2):
        expect = Q[0] @ np.asarray(a) @ np.linalg.inv(Q[1])
        errs.append(point_rmse_mm(q['src_points'], np.asarray(b), expect))
    tag = 'fp16' if use_amp else 'fp32'
    print(f'[equiv {tag}] 다시 회전한 입력의 예측 차이 RMSE 최대 {max(errs):.4f}mm, 중앙값 {np.median(errs):.4f}mm')
    return {'rmse_mm_max': float(max(errs)), 'rmse_mm_median': float(np.median(errs)), 'n': n}


def check_zeroshot(args, n=64, num_points=5000, steps=10, order=1, names=PUBLIC, batch_size=8):
    out = {}
    sets = sets_of('val')[:n]
    for name in names:
        model, _ = build_model(args, name)
        model = model.cuda().eval()
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        rows = evaluate_sets(sets, lambda ps: predict_pairs(model, ps, args, steps, order, 0.0, 0)[0], DEFAULT_INPUT,
                             num_points, cut_prob=0.0, batch_size=batch_size)
        df = pd.DataFrame(rows)
        ok = df[df['rmse_mm'].notna()] if 'rmse_mm' in df else df.iloc[:0]
        out[name] = {'n': len(df), 'n_nan': int(len(df) - len(ok)),
                     'rmse_median': float(ok['rmse_mm'].median()), 'rmse_mean': float(ok['rmse_mm'].mean()),
                     'rot_median': float(ok['rot_err_deg'].median()), 'trans_median': float(ok['trans_err_mm'].median()),
                     'rot>90': float((ok['rot_err_deg'] > 90).mean()), 'rmse<5mm': float((ok['rmse_mm'] < 5).mean()),
                     'sec_per_pair': (time.time() - t0) / len(df),
                     'peak_gb': torch.cuda.max_memory_allocated() / 1e9, 'steps': steps, 'order': order}
        print(f'[zeroshot {name} steps={steps} order={order}] {out[name]}')
        del model
        torch.cuda.empty_cache()
    return out


def check_memory(args, configs, init='Match2L'):
    from model.loss import regress_loss
    out = []
    for bs, num_points in configs:
        a = build_args(noise_sigma=0.1)
        model, _ = build_model(a, init)
        model = model.cuda().train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        scaler = torch.cuda.amp.GradScaler()
        ds = BiteEdaDataset('train', a, num_points=num_points, limit=bs * 4)
        col = make_collate()
        try:
            torch.cuda.reset_peak_memory_stats()
            times = []
            for it in range(4):
                batch = to_device(col([ds[i] for i in range(it * bs, (it + 1) * bs)]), 'cuda')
                torch.cuda.synchronize()
                t0 = time.time()
                PC, g, b = batch
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    d1, d2 = model(PC, PC.time, graph_list=g, bi_graph_list=b)
                    loss, _, _ = regress_loss(d2, d1, PC.gt_deg2, PC.gt_deg1, a.distance_weight)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                torch.cuda.synchronize()
                times.append(time.time() - t0)
            t0 = time.time()
            for i in range(bs):
                ds[i]
            data_sec = (time.time() - t0) / bs
            r = {'bs': bs, 'num_points': num_points, 'step_sec': float(np.median(times[1:])),
                 'peak_gb': torch.cuda.max_memory_allocated() / 1e9, 'data_sec_per_sample': data_sec,
                 'loss': float(loss)}
        except torch.cuda.OutOfMemoryError:
            r = {'bs': bs, 'num_points': num_points, 'oom': True}
        print(f'[memory] {r}')
        out.append(r)
        del model, opt
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs', 'check', 'e001.json'))
    ap.add_argument('--only', default='weights,coords,sigma,gt_leak,equiv,zeroshot,memory')
    ap.add_argument('--zs_n', type=int, default=64)
    ap.add_argument('--zs_steps', type=int, default=10)
    ap.add_argument('--zs_order', type=int, default=1)
    ap.add_argument('--zs_names', default=','.join(PUBLIC))
    ap.add_argument('--mem', default='4x5000,8x5000,10x5000,16x2500')
    a = ap.parse_args()
    torch.manual_seed(0)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    only = a.only.split(',')
    args = build_args(noise_sigma=0.0)
    res['env'] = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0)}
    if 'weights' in only:
        res['weights'] = check_weights()
    if 'coords' in only:
        res['coords'] = check_coords()
    if 'sigma' in only:
        res['sigma'] = check_sigma()
    if 'gt_leak' in only or 'equiv' in only:
        model, _ = build_model(args, 'Match2L')
        model = model.cuda().eval()
        if 'gt_leak' in only:
            res['gt_leak'] = check_gt_leak(model, args)
        if 'equiv' in only:
            res['equiv_fp32'] = check_equiv(model, args, use_amp=False)
            res['equiv_fp16'] = check_equiv(model, args, use_amp=True)
        del model
    if 'zeroshot' in only:
        key = f'zeroshot_s{a.zs_steps}_o{a.zs_order}_n{a.zs_n}'
        res[key] = check_zeroshot(args, a.zs_n, steps=a.zs_steps, order=a.zs_order, names=a.zs_names.split(','))
    if 'memory' in only:
        res['memory'] = check_memory(args, [tuple(int(x) for x in c.split('x')) for c in a.mem.split(',')])
    with open(a.out, 'w', encoding='utf-8') as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1, default=float)
    print(f'저장: {a.out}')


if __name__ == '__main__':
    main()
