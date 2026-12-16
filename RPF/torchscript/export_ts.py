"""학습된 RPF 체크포인트 → TorchScript(.pt). 원본과 결과를 비교·검증합니다. (rpf env, 레포 루트에서)

  python RPF/torchscript/export_ts.py --ckpt best --out RPF/runs/torchscript

하는 일
  1) 원본 모델(rpf_common.build_model)을 읽고 rpf_ts.RPFBite로 가중치를 옮김 (빠짐·남음 없어야 통과)
  2) 비교 (GPU)
     a. 직렬화 부호(z, hilbert) = 원본
     b. 같은 voxel에 점이 겹치지 않게 고른 입력에서 인코더·DiT 한 단계·전체 추론(같은 잡음) = 원본 (fp16 오차 수준)
     c. 실제 입력(점 겹침 있음): 원본끼리 두 번 돌린 차이(spconv 비결정성)와 TorchScript-원본 차이를 나란히
  3) torch.jit.script → <out>/rpf_bite.pt 저장 (CPU 가중치) → 다시 불러 eager와 같은지, CPU에서도 도는지 확인
  4) C++ 시험용 입력(<out>/sample/*.f32)과 기대 출력 저장
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                      # RPF/
sys.path.insert(0, HERE)
from rpf_common import RUNS_DIR, REPO_ROOT, build_model, pairs_to_batch, assembled_to_T  # noqa: E402
sys.path.insert(0, REPO_ROOT)
from bitedata import POINTS_DIR, SPLIT_CSV, SCALE_MM  # noqa: E402
from bitedata.poses import sample_pair, pose_rng  # noqa: E402
import rpf_ts  # noqa: E402


# ------------------------------------------------------------------ 가중치 이름 옮기기
BLOCK_RULES = [(r'^cpe\.0\.', 'cpe_conv.'), (r'^cpe\.1\.', 'cpe_fc.'), (r'^cpe\.2\.', 'cpe_norm.'),
               (r'^norm1\.0\.', 'norm1.'), (r'^norm2\.0\.', 'norm2.'), (r'^mlp\.0\.', 'mlp.')]


def _block(rest):
    for a, b in BLOCK_RULES:
        if re.match(a, rest):
            return re.sub(a, b, rest)
    return rest


def map_key(k):
    if k.startswith('flow_model.'):
        return 'dit.' + k[len('flow_model.'):]
    p = 'feature_extractor.encoder.'
    if not k.startswith(p):
        return None
    k = k[len(p):]
    if k.startswith('embedding.stem.conv.'):
        return 'encoder.stem_conv.' + k[len('embedding.stem.conv.'):]
    if k.startswith('embedding.stem.norm.'):
        return 'encoder.stem_norm.' + k[len('embedding.stem.norm.'):]
    m = re.match(r'^enc\.enc(\d)\.block(\d+)\.(.*)$', k)
    if m:
        s, i, rest = int(m[1]), int(m[2]), m[3]
        return (f'encoder.enc0.{i}.' if s == 0 else f'encoder.enc.{s - 1}.blocks.{i}.') + _block(rest)
    m = re.match(r'^enc\.enc(\d)\.down\.(.*)$', k)
    if m:
        s, rest = int(m[1]), m[2]
        return f'encoder.enc.{s - 1}.down.' + re.sub(r'^norm\.0\.', 'norm.', rest)
    m = re.match(r'^dec\.dec(\d)\.up\.(.*)$', k)
    if m:
        s, rest = int(m[1]), m[2]
        for a, b in ((r'^proj\.0\.', 'proj.'), (r'^proj\.1\.', 'proj_norm.'),
                     (r'^proj_skip\.0\.', 'skip.'), (r'^proj_skip\.1\.', 'skip_norm.')):
            if re.match(a, rest):
                return f'encoder.dec.{3 - s}.up.' + re.sub(a, b, rest)
    m = re.match(r'^dec\.dec(\d)\.block(\d+)\.(.*)$', k)
    if m:
        s, i, rest = int(m[1]), int(m[2]), m[3]
        return f'encoder.dec.{3 - s}.blocks.{i}.' + _block(rest)
    return None


def transfer(orig, ts_model):
    src = orig.state_dict()
    dst = ts_model.state_dict()
    new, unmapped = {}, []
    for k, v in src.items():
        nk = map_key(k)
        if nk is None:
            unmapped.append(k)
            continue
        assert nk in dst, f'대상에 없는 이름: {k} → {nk}'
        assert dst[nk].shape == v.shape, f'모양 다름: {k} {tuple(v.shape)} → {nk} {tuple(dst[nk].shape)}'
        new[nk] = v
    missing = [k for k in dst if k not in new]
    assert not unmapped, f'옮기지 못한 원본 가중치: {unmapped[:10]}'
    assert not missing, f'채워지지 않은 가중치: {missing[:10]}'
    ts_model.load_state_dict(new, strict=True)
    return len(new)


# ------------------------------------------------------------------ 도움 함수
def rot_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def T_diff(Ta, Tb):
    return rot_deg(Ta[:3, :3], Tb[:3, :3]), float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]))


def disable_shuffle(orig):
    enc = orig.feature_extractor.encoder
    enc.shuffle_orders = False
    for m in enc.modules():
        if hasattr(m, 'shuffle_orders'):
            m.shuffle_orders = False


def uncompile_dit():
    import rectified_point_flow.flow_model.layer as L
    if hasattr(L.DiTLayer.forward, '_torchdynamo_orig_callable'):
        L.DiTLayer.forward = L.DiTLayer.forward._torchdynamo_orig_callable


def load_pair(name, variant='full', n=2500):
    z = np.load(os.path.join(POINTS_DIR, name + '.npz'))
    return sample_pair(z, pose_rng(name, 0), n, cut_prob=1.0 if variant == 'cut' else 0.0)


def dedupe_pair(pair):
    """정규화 좌표에서 같은 voxel에 두 점 이상 들어가지 않을 때까지 뒤쪽 중복 점을 뺌."""
    p = dict(pair)
    for _ in range(20):
        b, _ = pairs_to_batch([p], device='cpu')
        c = b['pointclouds'][0]
        g = torch.div(c - c.min(0)[0], torch.tensor(rpf_ts.GRID_SIZE), rounding_mode='trunc').long()
        key = (g[:, 0] * 4096 + g[:, 1]) * 4096 + g[:, 2]
        _, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
        first = torch.full((len(cnt),), len(key), dtype=torch.long).scatter_reduce(0, inv, torch.arange(len(key)), 'amin')
        keep = torch.zeros(len(key), dtype=torch.bool)
        keep[first] = True
        if keep.all():
            return p
        nl = len(p['ref_points'])
        kl, ku = keep[:nl].numpy(), keep[nl:].numpy()
        p['ref_points'], p['ref_normals'] = p['ref_points'][kl], p['ref_normals'][kl]
        p['src_points'], p['src_normals'] = p['src_points'][ku], p['src_normals'][ku]
    raise RuntimeError('중복 제거 실패')


def orig_predict(orig, pair, noise):
    batch, info = pairs_to_batch([pair])
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        lat = orig._encode(batch)
        out = orig.sample_rectified_flow(batch, lat, x_1=noise.unsqueeze(0))
    return np.asarray(assembled_to_T(batch, info, out)[0])


def ts_predict(m, pair, noise, steps=50):
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device='cuda')
    with torch.no_grad():
        T = m(t(pair['ref_points'] * SCALE_MM), t(pair['ref_normals']), t(pair['src_points'] * SCALE_MM),
              t(pair['src_normals']), 1, steps, noise.unsqueeze(0))[0].cpu().numpy()
    T = T.copy()
    T[:3, 3] /= SCALE_MM                       # mm → 입력 단위(mm/50)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='best', help='best | last | 경로')
    ap.add_argument('--exp_name', default='bite_rpf')
    ap.add_argument('--out', default=os.path.join(RUNS_DIR, 'torchscript'))
    ap.add_argument('--n_real', type=int, default=20, help='점 겹침이 있는 실제 입력 비교 세트 수')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    report = {}
    torch.manual_seed(0)

    ck = {'best': 'best.ckpt', 'last': 'last.ckpt'}.get(a.ckpt)
    ck = os.path.join(RUNS_DIR, 'saved_model', a.exp_name, ck) if ck else a.ckpt
    orig = build_model(ck)[0].cuda().eval()
    disable_shuffle(orig)
    uncompile_dit()
    ts_model = rpf_ts.RPFBite(half_attention=True).eval()
    report['n_tensors'] = transfer(orig, ts_model)
    ts_model = ts_model.cuda()
    print(f'[가중치] {report["n_tensors"]}개 옮김, 빠짐·남음 없음 | 체크포인트 {ck}')

    # a. 직렬화
    from rectified_point_flow.encoder.pointtransformerv3.serialization import encode
    worst = 0
    for d in range(1, 11):
        g = torch.randint(0, 2 ** d, (3000, 3), device='cuda')
        for order, mine in (('z', rpf_ts.z_order_encode(g, d)), ('hilbert', rpf_ts.hilbert_encode(g, d))):
            worst = max(worst, int((encode(g, None, d, order) != mine).sum()))
    report['serialize_mismatch'] = worst
    print(f'[직렬화] z·hilbert 부호 불일치 {worst}개 (깊이 1~10)')

    import pandas as pd
    s = pd.read_csv(SPLIT_CSV, encoding='utf-8-sig')
    names = s[s.split == 'test'].set.tolist()

    # b. 점 겹침 없는 입력
    pair = dedupe_pair(load_pair(names[0]))
    batch, info = pairs_to_batch([pair])
    nl = len(pair['ref_points'])
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.float16):
            lat1 = orig._encode(batch)
            lat2 = orig._encode(batch)
        f_ts = ts_model.encoder(batch['pointclouds'][0], batch['pointclouds_normals'][0])
    report['dedup_points'] = [nl, len(pair['src_points'])]
    report['enc_orig_repeat_rel'] = rel(lat1['feat'], lat2['feat'])
    report['enc_rel'] = rel(f_ts, lat1['feat'])
    print(f'[인코더, 겹침 없음 {nl}+{len(pair["src_points"])}점] 원본 반복 상대차 {report["enc_orig_repeat_rel"]:.2e} | '
          f'TorchScript 구현-원본 상대차 {report["enc_rel"]:.2e}')

    x = torch.randn(1, batch['pointclouds'].shape[1], 3, device='cuda')
    tt = torch.full((1,), 0.7, device='cuda')
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.float16):
            v_o = orig.flow_model(x=x, timesteps=tt, latent=lat1, scales=batch['scales'], anchor_indices=batch['anchor_indices'])
        cond = ts_model.dit.condition(lat1['feat'].float(), batch['pointclouds'][0], batch['pointclouds_normals'][0], batch['scales'][0])
        v_t = ts_model.dit(x, tt, cond[0], cond[1], cond[2], nl)
    report['dit_rel'] = rel(v_t, v_o)
    print(f'[DiT 한 단계, 같은 특징] 상대차 {report["dit_rel"]:.2e}')

    noise = torch.randn(batch['pointclouds'].shape[1], 3, device='cuda')
    T_o = orig_predict(orig, pair, noise)
    T_t = ts_predict(ts_model, pair, noise)
    d = T_diff(T_o, T_t)
    report['e2e_dedup'] = {'rot_deg': d[0], 'trans_mm': d[1] * SCALE_MM}
    print(f'[전체 추론, 겹침 없음, 같은 잡음] 회전차 {d[0]:.3f}°, 이동차 {d[1] * SCALE_MM:.3f}mm')

    # c. 실제 입력 (점 겹침 있음)
    rows = []
    for name in names[:a.n_real]:
        p = load_pair(name)
        nz = torch.randn(len(p['ref_points']) + len(p['src_points']), 3, device='cuda')
        T1, T2, Tt = orig_predict(orig, p, nz), orig_predict(orig, p, nz), ts_predict(ts_model, p, nz)
        r12, t12 = T_diff(T1, T2)
        r1t, t1t = T_diff(T1, Tt)
        rows.append({'set': name, 'orig_vs_orig_deg': r12, 'orig_vs_orig_mm': t12 * SCALE_MM,
                     'ts_vs_orig_deg': r1t, 'ts_vs_orig_mm': t1t * SCALE_MM})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, 'compare_real.csv'), index=False, encoding='utf-8-sig')
    report['real'] = {k: {'median': float(df[k].median()), 'max': float(df[k].max())} for k in df.columns if k != 'set'}
    print(f'[실제 입력 {len(df)}세트, 같은 잡음] 회전차 중앙값/최대: 원본끼리 {df.orig_vs_orig_deg.median():.2f}/{df.orig_vs_orig_deg.max():.2f}° '
          f'| TorchScript-원본 {df.ts_vs_orig_deg.median():.2f}/{df.ts_vs_orig_deg.max():.2f}°')
    print(f'                               이동차 중앙값/최대: 원본끼리 {df.orig_vs_orig_mm.median():.2f}/{df.orig_vs_orig_mm.max():.2f}mm '
          f'| TorchScript-원본 {df.ts_vs_orig_mm.median():.2f}/{df.ts_vs_orig_mm.max():.2f}mm')

    # 3) script → 저장 → 불러오기
    t0 = time.time()
    scripted = torch.jit.script(rpf_ts.RPFBite(half_attention=True).eval())
    scripted.load_state_dict(ts_model.state_dict())
    scripted = scripted.cpu().eval()
    pt = os.path.join(a.out, 'rpf_bite.pt')
    scripted.save(pt)
    report['pt'] = {'path': pt, 'mb': os.path.getsize(pt) / 2 ** 20, 'script_sec': time.time() - t0}
    loaded = torch.jit.load(pt, map_location='cuda').eval()
    T_l = ts_predict(loaded, pair, noise)
    dl = T_diff(T_t, T_l)
    report['loaded_vs_eager'] = {'rot_deg': dl[0], 'trans_mm': dl[1] * SCALE_MM}
    print(f'[저장·불러오기] {pt} ({report["pt"]["mb"]:.0f} MB) | 불러온 .pt - eager 회전차 {dl[0]:.2e}°, 이동차 {dl[1] * SCALE_MM:.2e}mm')

    cpu = torch.jit.load(pt, map_location='cpu').eval()
    tc = lambda v: torch.as_tensor(v, dtype=torch.float32)
    t0 = time.time()
    with torch.no_grad():
        Tc = cpu(tc(pair['ref_points'] * SCALE_MM), tc(pair['ref_normals']), tc(pair['src_points'] * SCALE_MM),
                 tc(pair['src_normals']), 1, 50, noise.cpu().unsqueeze(0))[0].numpy().copy()
    Tc[:3, 3] /= SCALE_MM
    dc = T_diff(T_t, Tc)
    report['cpu'] = {'rot_deg': dc[0], 'trans_mm': dc[1] * SCALE_MM, 'sec': time.time() - t0}
    print(f'[CPU 실행] 50단계 {report["cpu"]["sec"]:.1f}초 | GPU 결과와 회전차 {dc[0]:.3f}°, 이동차 {dc[1] * SCALE_MM:.3f}mm')

    # 4) C++ 시험 입력
    sd = os.path.join(a.out, 'sample')
    os.makedirs(sd, exist_ok=True)
    for nm, arr in (('lower_points', pair['ref_points'] * SCALE_MM), ('lower_normals', pair['ref_normals']),
                    ('upper_points', pair['src_points'] * SCALE_MM), ('upper_normals', pair['src_normals']),
                    ('noise', noise.cpu().numpy())):
        np.asarray(arr, np.float32).tofile(os.path.join(sd, nm + '.f32'))
    T_mm = T_t.copy()
    T_mm[:3, 3] *= SCALE_MM
    np.savetxt(os.path.join(sd, 'expected_T_mm.txt'), T_mm, fmt='%.6f')
    with open(os.path.join(a.out, 'export_report.json'), 'w', encoding='utf-8') as fp:
        json.dump(report, fp, ensure_ascii=False, indent=1)
    print('보고서:', os.path.join(a.out, 'export_report.json'))


if __name__ == '__main__':
    main()
