"""GARF 체크포인트 → 단일 TorchScript 파일(garf_ts.pt) (T-018 E003).

  python GARF/torchscript/export_ts.py --ckpt GARF/runs/saved_model/t015_e006/best_raw.ckpt --out GARF/runs/torchscript/garf_ts.pt
  (개발용) --ckpt GARF/runs/saved_model/bite_garf_pub/last.ckpt --out GARF/runs/torchscript/dev_pub_last/garf_ts.pt

하는 일
1. 가중치 이름 바꾸기와 적재 점검(빠짐·남음·모양), perms 기본값(seed 0) 저장
2. torch.jit.script → 저장 → 다시 불러오기
3. export_opnames로 연산 목록 저장, aten/prim 밖 연산(외부 확장) 검사
4. eager·script·재로드 모델이 같은 입력·시작 자세에서 같은 결과를 내는지(장치별), CPU 실행 확인
5. C++ 시험 입력(sample/*.f32)과 기대 출력(expected_T_mm.txt, 같은 시작 자세) 저장
결과: --out 옆 export_report.json, opnames.txt, sample/
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from weights import load_ckpt, sha256  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
LOCAL_POINTS = os.path.join(REPO, 'GARF', 'runs', 'torchscript', 'points_v1_local')


def sample_input(points_dir, name=None, variant='full', num_points=2500):
    """검증 분할 첫 세트를 원본 평가와 같은 고정 자세로 → mm 점·법선 (float32)."""
    sys.path.insert(0, REPO)
    import pandas as pd
    from bitedata import SPLIT_CSV
    from bitedata.poses import pose_rng, sample_pair
    if name is None:
        split = pd.read_csv(SPLIT_CSV, encoding='utf-8-sig')
        name = split.loc[split['split'] == 'val', 'set'].tolist()[0]
    z = np.load(os.path.join(points_dir, name + '.npz'))
    pair = sample_pair(z, pose_rng(name, 0), num_points, cut_prob=1.0 if variant == 'cut' else 0.0)
    f = lambda k, s=1.0: (pair[k].astype(np.float32) * np.float32(s))
    return name, f('ref_points', 50.0), f('ref_normals'), f('src_points', 50.0), f('src_normals')


def rot_deg(Ra, Rb):
    """두 회전의 각도 차(°). 작은 각에서도 정확한 atan2(|skew|, (tr-1)/2)."""
    M = Ra @ Rb.T
    s = 0.5 * np.linalg.norm([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
    return float(np.degrees(np.arctan2(s, (np.trace(M) - 1) / 2)))


def tdiff(a, b):
    a, b = a.cpu().numpy(), b.cpu().numpy()
    return {'rot_deg': max(rot_deg(x[:3, :3], y[:3, :3]) for x, y in zip(a, b)),
            'trans_mm': float(np.abs(a[:, :3, 3] - b[:, :3, 3]).max()), 'max_abs': float(np.abs(a - b).max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--half_attention', type=int, default=1)
    ap.add_argument('--points_dir', default=LOCAL_POINTS)
    ap.add_argument('--K', type=int, default=2, help='검증용 답 개수')
    a = ap.parse_args()
    torch._C._jit_set_texpr_fuser_enabled(False)      # 첫 호출과 이후 호출 수치를 같게 (C++ 예제 기본값과 같음)
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    rep = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'torch': torch.__version__,
           'ckpt_sha256': sha256(a.ckpt), 'half_attention': bool(a.half_attention), 'texpr_fuser': False}

    model, lrep = load_ckpt(a.ckpt, half_attention=bool(a.half_attention))
    rep['load'] = lrep
    print(f"가중치 {lrep['n_loaded']}개 적재, 미사용 {lrep['n_unused']}개, perms {lrep['perms']}", flush=True)

    t0 = time.time()
    scripted = torch.jit.script(model)
    scripted.save(a.out)
    rep['script_sec'] = time.time() - t0
    rep['pt_bytes'] = os.path.getsize(a.out)
    rep['pt_sha256'] = sha256(a.out)
    ops = sorted(set(torch.jit.export_opnames(scripted)))
    open(os.path.join(out_dir, 'opnames.txt'), 'w').write('\n'.join(ops) + '\n')
    ns = sorted({o.split('::')[0] for o in ops})
    rep['opnames'] = {'n': len(ops), 'namespaces': ns, 'non_aten_prim': [o for o in ops if o.split('::')[0] not in ('aten', 'prim')]}
    print(f"저장 {a.out} ({rep['pt_bytes'] / 2**20:.1f} MB), 연산 {len(ops)}개, 이름공간 {ns}", flush=True)

    name, lp, ln, up, un = sample_input(a.points_dir)
    rep['sample_set'] = name
    checks = {}
    for dev in (['cuda'] if torch.cuda.is_available() else []) + ['cpu']:
        e = model.to(dev)
        r = torch.jit.load(a.out, map_location=dev)
        T = lambda x: torch.as_tensor(x).to(dev)
        torch.manual_seed(0)
        init = r.initial_poses(a.K, torch.device(dev)).clone()
        with torch.inference_mode():
            out_e = e(T(lp), T(ln), T(up), T(un), a.K, 20, init, True)
            out_s = scripted.to(dev)(T(lp), T(ln), T(up), T(un), a.K, 20, init, True)
            out_r = r(T(lp), T(ln), T(up), T(un), a.K, 20, init, True)
            torch.manual_seed(0)
            out_n = r(T(lp), T(ln), T(up), T(un), a.K, 20, None, True)          # 내부 난수 = 같은 seed의 initial_poses
        R = out_r[:, :3, :3].cpu().numpy()
        checks[dev] = {'eager_vs_script': tdiff(out_e, out_s), 'script_vs_reload': tdiff(out_s, out_r),
                       'internal_noise_vs_explicit': tdiff(out_n, out_r), 'dtype': str(out_r.dtype),
                       'shape': list(out_r.shape), 'finite': bool(torch.isfinite(out_r).all()),
                       'orth_err': float(np.abs(R @ R.transpose(0, 2, 1) - np.eye(3)).max()),
                       'det_min': float(np.linalg.det(R).min()), 'T0': out_r[0].cpu().numpy().tolist()}
        print(dev, json.dumps({k: v for k, v in checks[dev].items() if k != 'T0'}), flush=True)
        if dev == 'cuda' or not torch.cuda.is_available():
            sd = os.path.join(out_dir, 'sample')
            os.makedirs(sd, exist_ok=True)
            for k, arr in (('lower_points', lp), ('lower_normals', ln), ('upper_points', up), ('upper_normals', un),
                           ('initial', init.cpu().numpy().astype(np.float32))):
                np.ascontiguousarray(arr, np.float32).tofile(os.path.join(sd, k + '.f32'))
            np.savetxt(os.path.join(sd, f'expected_T_mm_{dev}.txt'), out_r.cpu().numpy().reshape(-1, 4), fmt='%.17g')
            json.dump({'set': name, 'n_lower': len(lp), 'n_upper': len(up), 'K': a.K, 'num_steps': 20, 'osi': True,
                       'device': dev, 'initial_from': 'torch.manual_seed(0); initial_poses(K) on ' + dev},
                      open(os.path.join(sd, 'sample.json'), 'w'), indent=1)
    # CPU 기대 출력도 같은 시작 자세로 저장 (CUDA 시작 자세 재사용)
    if torch.cuda.is_available():
        r = torch.jit.load(a.out, map_location='cpu')
        init = torch.as_tensor(np.fromfile(os.path.join(out_dir, 'sample', 'initial.f32'), np.float32).reshape(a.K, 2, 7))
        with torch.inference_mode():
            oc = r(torch.as_tensor(lp), torch.as_tensor(ln), torch.as_tensor(up), torch.as_tensor(un), a.K, 20, init, True)
        np.savetxt(os.path.join(out_dir, 'sample', 'expected_T_mm_cpu.txt'), oc.numpy().reshape(-1, 4), fmt='%.17g')
        Tc = np.loadtxt(os.path.join(out_dir, 'sample', 'expected_T_mm_cuda.txt')).reshape(-1, 4, 4)
        checks['cpu_vs_cuda_same_initial'] = {'rot_deg': max(rot_deg(x[:3, :3], y[:3, :3]) for x, y in zip(oc.numpy(), Tc)),
                                              'trans_mm': float(np.abs(oc.numpy()[:, :3, 3] - Tc[:, :3, 3]).max())}
        print('cpu vs cuda', checks['cpu_vs_cuda_same_initial'], flush=True)
    rep['checks'] = checks
    rep['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    json.dump(rep, open(os.path.join(out_dir, 'export_report.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('보고서', os.path.join(out_dir, 'export_report.json'))


if __name__ == '__main__':
    main()
