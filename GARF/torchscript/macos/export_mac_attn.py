"""T-019 E008 조사: MPS attention 계산 방식을 바꾼 macOS `.pt` 만들기와 기존 `.pt` 대조.

기존 `garf_ts_mac.pt`의 가중치를 그대로 쓰고 Denoiser 층만 `EncoderLayerMac`(garf_mac.py)으로 바꿔 저장한다.
CPU 경로는 바뀌지 않으므로 CPU 출력은 기존 `.pt`와 비트 단위로 같아야 한다. MPS 출력 차이와 시간을 기록한다.

  PYTORCH_ENABLE_MPS_FALLBACK=0 python GARF/torchscript/macos/export_mac_attn.py \
      --src_pt <garf_ts_mac.pt> --sample <sample(K=2)> --sample_k1 <sample_k1> --explicit --chunk 0 \
      --out <garf_ts_mac_explicit.pt>
"""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from garf_mac import GarfBiteMac, set_mps_attention  # noqa: E402
from export_mac import tdiff, props  # noqa: E402
from weights import sha256  # noqa: E402


def load_sample(d, dev):
    ld = lambda k, s: torch.as_tensor(np.fromfile(os.path.join(d, k + '.f32'), np.float32).reshape(s)).to(dev)
    return [ld('lower_points', (-1, 3)), ld('lower_normals', (-1, 3)), ld('upper_points', (-1, 3)),
            ld('upper_normals', (-1, 3)), ld('initial', (-1, 2, 7))]


def run(m, s, dev, repeat):
    Ts, ts = [], []
    for _ in range(repeat):
        if dev == 'mps':
            torch.mps.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            T = m(s[0], s[1], s[2], s[3], s[4].shape[0], 20, s[4], True)
        if dev == 'mps':
            torch.mps.synchronize()
        ts.append(time.perf_counter() - t0)
        Ts.append(T.cpu().numpy())
    return Ts, ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src_pt', required=True)
    ap.add_argument('--sample', required=True)
    ap.add_argument('--sample_k1', required=True)
    ap.add_argument('--explicit', action='store_true')
    ap.add_argument('--chunk', type=int, default=0)
    ap.add_argument('--half', action='store_true')
    ap.add_argument('--repeat', type=int, default=4)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') != '1'
    torch._C._jit_set_texpr_fuser_enabled(False)
    rep = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'torch': torch.__version__,
           'git': torch.version.git_version[:8], 'src_pt': a.src_pt, 'src_sha256': sha256(a.src_pt),
           'attn': {'explicit': a.explicit, 'chunk': a.chunk, 'half_mps': a.half}}
    model = GarfBiteMac(half_attention=True)
    model.load_state_dict(torch.jit.load(a.src_pt, map_location='cpu').state_dict(), strict=True)
    set_mps_attention(model.eval(), a.explicit, a.chunk, a.half)
    sm = torch.jit.script(model)
    sm.save(a.out)
    ops = sorted(set(torch.jit.export_opnames(sm)))
    src_ops = sorted(set(torch.jit.export_opnames(torch.jit.load(a.src_pt, map_location='cpu'))))
    rep['pt'] = {'path': a.out, 'bytes': os.path.getsize(a.out), 'sha256': sha256(a.out), 'n_ops': len(ops),
                 'ops_added': sorted(set(ops) - set(src_ops)), 'ops_removed': sorted(set(src_ops) - set(ops))}
    print('저장', json.dumps(rep['pt'], ensure_ascii=False), flush=True)
    res = {}
    for dev in ('cpu', 'mps'):
        s2 = load_sample(a.sample, dev)
        new, src = torch.jit.load(a.out, map_location=dev), torch.jit.load(a.src_pt, map_location=dev)
        Tn, _ = run(new, s2, dev, 1)
        To, _ = run(src, s2, dev, 1)
        res[f'{dev}_k2_new_vs_src'] = tdiff(Tn[0], To[0])
        res[f'{dev}_k2_props'] = props(Tn[0])
        if dev == 'mps':
            np.savetxt(os.path.splitext(a.out)[0] + '_expected_T_mm_mps_k2.txt', Tn[0].reshape(-1, 4), fmt='%.17g')
            s1 = load_sample(a.sample_k1, dev)
            for name, m in (('new', new), ('src', src)):
                Ts, ts = run(m, s1, dev, a.repeat + 1)
                res[f'mps_k1_{name}_sec'] = {'first': ts[0], 'median_after_first': statistics.median(ts[1:])}
                res[f'mps_k1_{name}_repeat_identical'] = all(np.array_equal(Ts[0], t) for t in Ts[1:])
            res['mps_driver_MB'] = torch.mps.driver_allocated_memory() / 2**20
    rep['result'] = res
    rep['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    for k, v in res.items():
        print(k, v, flush=True)
    json.dump(rep, open(os.path.splitext(a.out)[0] + '_report.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
