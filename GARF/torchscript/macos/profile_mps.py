"""T-019 E008 보조: MPS 시간 분해와 torch 버전 비교 (Python, TorchScript `.pt` + 연산 단위 측정).

  python GARF/torchscript/macos/profile_mps.py <garf_ts_mac.pt> <sample_dir> <out.json> [repeat=5]

1. 단계별 시간: normalize / encode / sample(OSI + 20단계) / to_matrix (동기화 후, 첫 호출 제외 중앙값)
2. Denoiser 1회 호출을 층별 구간(modulation, norm+qkv, 턱별 attention, 전체 attention, out, feed-forward)으로 나눠
   구간마다 동기화하며 잰다. `.pt`의 하위 모듈을 그대로 호출하므로 계산은 TorchScript forward와 같다.
3. 같은 모양의 단일 연산(Linear, SDPA, layer_norm, gelu)을 fp32·fp16으로 재고, SDPA는 드라이버 할당 증가량도 잰다.
4. torch.profiler(CPU 쪽)로 Denoiser 1회 호출의 연산별 호출 수와 CPU 시간을 기록한다.
MPS 전용이다. 자동 CPU 대체는 꺼야 한다(PYTORCH_ENABLE_MPS_FALLBACK=0).
"""
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from garf_ts import nerf_embed, quaternion_apply, inference_sigmas  # noqa: E402

DEV = torch.device('mps')
sync = torch.mps.synchronize


def timed(fn, repeat, warm=1):
    for _ in range(warm):
        fn()
    sync()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def denoiser_sections(dn, x, t, latent, coord, normal, scale_emb, n_lower):
    """garf_ts.Denoiser.forward와 같은 계산을 구간별 동기화로 잰다. 반환 (출력, {구간: 초})."""
    sec = {}

    def mark(name, t0):
        sync()
        sec[name] = sec.get(name, 0.0) + time.perf_counter() - t0
        return time.perf_counter()

    t0 = time.perf_counter()
    K, N, m = x.shape[0], coord.shape[0], 10
    part = torch.ones(N, dtype=torch.int64, device=DEV)
    part[:n_lower] = 0
    rot = x[:, :, 3:][:, part]
    xyz = quaternion_apply(rot, coord.unsqueeze(0).expand(K, -1, -1))
    nrm = quaternion_apply(rot, normal.unsqueeze(0).expand(K, -1, -1))
    cat = torch.cat([latent.unsqueeze(0).expand(K, -1, -1), nerf_embed(xyz, m), nerf_embed(nrm, m),
                     scale_emb[part].unsqueeze(0).expand(K, -1, -1)], -1)
    shape_emb = dn.shape_embedding(cat)
    x_emb = dn.param_fc(nerf_embed(x, m)) + dn.ref_part_emb(torch.tensor([1, 0], device=DEV)).unsqueeze(0)
    h = x_emb[:, part] + shape_emb
    ts = t.reshape(1)
    t0 = mark('embed', t0)
    B = h.shape[0]
    for layer in [getattr(dn.layers, str(i)) for i in range(6)]:
        s1, b1 = layer.norm1.modulation(ts)
        s2, b2 = layer.norm2.modulation(ts)
        t0 = mark('modulation', t0)
        q, k, v = layer._qkv(layer.self_qkv(layer.norm1(h, s1, b1)))
        t0 = mark('norm+qkv', t0)
        o = torch.cat([F.scaled_dot_product_attention(q[:, :, :n_lower], k[:, :, :n_lower], v[:, :, :n_lower]),
                       F.scaled_dot_product_attention(q[:, :, n_lower:], k[:, :, n_lower:], v[:, :, n_lower:])], 2)
        t0 = mark('attn_jaw', t0)
        h = h + layer.self_out(o.to(h.dtype).transpose(1, 2).reshape(B, N, 512))
        t0 = mark('attn_out', t0)
        q, k, v = layer._qkv(layer.global_qkv(layer.norm2(h, s2, b2)))
        t0 = mark('norm+qkv', t0)
        o = F.scaled_dot_product_attention(q, k, v)
        t0 = mark('attn_global', t0)
        h = h + layer.global_out(o.to(h.dtype).transpose(1, 2).reshape(B, N, 512))
        t0 = mark('attn_out', t0)
        h = h + layer.ff_out(layer.ff_geglu(layer.norm3(h)))
        t0 = mark('feed_forward', t0)
    pooled = torch.stack([h[:, :n_lower].mean(1), h[:, n_lower:].mean(1)], 1)
    out = torch.cat([dn.mlp_out_trans(pooled), dn.mlp_out_rot(pooled)], -1)
    mark('head', t0)
    return out, sec


def op_bench(repeat):
    res = {}
    n, d = 5000, 512
    for dt in (torch.float32, torch.float16):
        tag = 'fp32' if dt == torch.float32 else 'fp16'
        a = torch.randn(1, n, d, device=DEV, dtype=dt)
        for name, (i, o) in {'linear_512x1536(qkv)': (512, 1536), 'linear_512x512(out)': (512, 512),
                             'linear_512x4096(geglu)': (512, 4096), 'linear_2048x512(ff_out)': (2048, 512)}.items():
            w = torch.randn(o, i, device=DEV, dtype=dt) * 0.02
            xi = a if i == 512 else torch.randn(1, n, i, device=DEV, dtype=dt)
            res[f'{name}/{tag}'] = timed(lambda: F.linear(xi, w), repeat)
        for name, L in {'sdpa_global(1,8,5000,64)': 5000, 'sdpa_jaw(1,8,2500,64)': 2500}.items():
            q, k, v = (torch.randn(1, 8, L, 64, device=DEV, dtype=dt) for _ in range(3))
            torch.mps.empty_cache()
            sync()
            before = torch.mps.driver_allocated_memory()
            res[f'{name}/{tag}'] = timed(lambda: F.scaled_dot_product_attention(q, k, v), repeat)
            res[f'{name}/{tag}/driver_MB_increase'] = (torch.mps.driver_allocated_memory() - before) / 2**20
            # 명시적 계산(softmax(QK^T)V)과 비교: SDPA가 행렬을 통째로 만드는지 가늠
            res[f'{name}/{tag}/explicit'] = timed(
                lambda: torch.softmax(q @ k.transpose(-1, -2) * 0.125, -1) @ v, repeat)
        res[f'layer_norm(1,5000,512)/{tag}'] = timed(lambda: F.layer_norm(a, [d]), repeat)
        g = torch.randn(1, n, 2048, device=DEV, dtype=dt)
        res[f'gelu(1,5000,2048)/{tag}'] = timed(lambda: F.gelu(g), repeat)
    return res


def main():
    pt, d, out = sys.argv[1:4]
    repeat = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') != '1'
    torch._C._jit_set_texpr_fuser_enabled(False)
    m = torch.jit.load(pt, map_location='mps')
    rd = lambda n, c: torch.from_numpy(np.fromfile(f'{d}/{n}.f32', np.float32).reshape(-1, c)).to(DEV)
    lp, ln, up, un = rd('lower_points', 3), rd('lower_normals', 3), rd('upper_points', 3), rd('upper_normals', 3)
    init = rd('initial', 7).reshape(-1, 2, 7)
    n_l = lp.shape[0]
    res = {'torch': torch.__version__, 'git': torch.version.git_version[:8], 'K': init.shape[0], 'repeat': repeat}
    with torch.inference_mode():
        # 1. 단계별
        st = {k: [] for k in ('normalize', 'encode', 'sample', 'to_matrix')}
        for _ in range(repeat + 1):
            t = [time.perf_counter()]
            xyz, nrm, scale, cen = m.normalize(lp, ln, up, un); sync(); t.append(time.perf_counter())
            lat = m.encode(xyz, nrm, n_l, None); sync(); t.append(time.perf_counter())
            x, _, _ = m.sample(lat, xyz, nrm, scale, n_l, init, 20, True, False); sync(); t.append(time.perf_counter())
            T = m.to_matrix(x[:, 1], cen); sync(); t.append(time.perf_counter())
            for k, a, b in zip(st, t[:-1], t[1:]):
                st[k].append(b - a)
        res['stages_first'] = {k: v[0] for k, v in st.items()}
        res['stages_median'] = {k: statistics.median(v[1:]) for k, v in st.items()}
        res['T'] = T.tolist()
        res['driver_MB_after_sample'] = torch.mps.driver_allocated_memory() / 2**20
        res['current_MB_after_sample'] = torch.mps.current_allocated_memory() / 2**20
        # 2. Denoiser 구간별 (첫 단계 입력, 동기화 포함이라 합은 실제보다 조금 크다)
        xs = init.float().clone()
        xs[:, 0] = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], device=DEV)
        semb = nerf_embed(scale, 10)
        tt = inference_sigmas(20, DEV)[0] * 1000.0
        ref = m.denoiser(xs, tt, lat, xyz, nrm, semb, n_l)
        secs = []
        for _ in range(repeat + 1):
            o, s = denoiser_sections(m.denoiser, xs, tt, lat, xyz, nrm, semb, n_l)
            secs.append(s)
        res['denoiser_section_check_max_abs'] = float((o - ref).abs().max())
        res['denoiser_sections_median'] = {k: statistics.median(s[k] for s in secs[1:]) for k in secs[0]}
        res['denoiser_call_median'] = timed(lambda: m.denoiser(xs, tt, lat, xyz, nrm, semb, n_l), repeat)
        # 3. 단일 연산
        res['ops'] = op_bench(repeat)
        # 4. profiler (CPU 쪽 디스패치 시간과 호출 수)
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            m.denoiser(xs, tt, lat, xyz, nrm, semb, n_l)
            sync()
        ka = sorted(prof.key_averages(), key=lambda e: -e.self_cpu_time_total)
        res['profiler_top'] = [{'op': e.key, 'count': e.count, 'self_cpu_ms': e.self_cpu_time_total / 1e3}
                               for e in ka[:25]]
        res['profiler_total_ops'] = sum(e.count for e in ka)
    json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ('torch', 'stages_median', 'denoiser_call_median',
                                          'denoiser_sections_median', 'driver_MB_after_sample')}, indent=1))


if __name__ == '__main__':
    main()
