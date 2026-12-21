"""환자 자료가 아닌 합성 교합 입력(sample 폴더)을 결정적으로 만듭니다 (T-018 보완, 장치·플랫폼 간 수치 대조용).

  python GARF/torchscript/make_synth_sample.py [--out GARF/runs/torchscript/synth_sample] [--seed 0] [--n 2500] [--K 2]
  # 기대 출력(같은 시작 자세)을 같은 폴더에 저장 → C++ garf_infer가 자동 비교
  python GARF/torchscript/run_pt.py <garf_ts.pt> <out> cuda <out>/expected_T_mm_cuda.txt 1 1 2
  python GARF/torchscript/run_pt.py <garf_ts.pt> <out> cpu  <out>/expected_T_mm_cpu.txt  1 1 2

만드는 것 (export_ts.py의 sample/과 같은 형식, float32 little-endian):
  lower_points.f32, lower_normals.f32, upper_points.f32, upper_normals.f32   (n,3), 점은 mm
  initial.f32                                                               (K,2,7) 시작 자세 [이동 3, 사원수 wxyz]
  sample.json                                                               생성 조건과 파일별 SHA-256

모양: 턱 크기(폭 약 50 mm)의 U자 아치 띠 위 높이장 표면과 치아 모양 둔덕입니다. 상악은 뒤집은 다른 둔덕 표면을 임의의 강체 변환으로 옮겨 놓습니다.
교합 정확도 평가용이 아니라 같은 입력에서 장치(CUDA·CPU·MPS)와 플랫폼(Windows·Linux·macOS) 사이 결과를 비교하기 위한 입력입니다.

플랫폼 간 비트 일치를 위해:
- 난수는 numpy PCG64의 균등 난수(random)만 씁니다. 정규 난수는 내부 log 구현 차이 가능성이 있어 쓰지 않습니다.
- 계산은 IEEE 754에서 정확히 반올림되는 +, −, ×, ÷, sqrt만 씁니다(sin·cos·exp·log 없음).
- 점 좌표는 1/1024 mm 격자로 반올림합니다.
numpy만 필요합니다(torch 불필요). 다른 장비에서 만든 결과와 sample.json의 sha256이 같으면 입력이 같습니다.
"""
import argparse
import hashlib
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUT = os.path.join(REPO, 'GARF', 'runs', 'torchscript', 'synth_sample')
VERSION = 1


def arch(x):
    """아치 중심선 y = 40 − x²/16 (mm)와 기울기."""
    return 40.0 - x * x / 16.0, -x / 8.0


def height_field(x, y, centers, amp, width, base):
    """높이장 z = base + Σ amp / (1 + r²/width²) (치아 둔덕)과 편미분 (∂z/∂x, ∂z/∂y). 유리함수만 사용."""
    z = np.full_like(x, base)
    zx = np.zeros_like(x)
    zy = np.zeros_like(x)
    w2 = width * width
    for (cx, cy), a in zip(centers, amp):
        dx, dy = x - cx, y - cy
        q = 1.0 + (dx * dx + dy * dy) / w2
        z = z + a / q
        g = -a / (q * q) * 2.0 / w2
        zx = zx + g * dx
        zy = zy + g * dy
    return z, zx, zy


def jaw_surface(rng, n, centers, amp, width, base, band=5.0):
    """아치 띠(|y − 중심선| < band, |x| < 25) 안에서 균등 기각 표본 n개 → (점 mm, 위쪽 단위 법선)."""
    pts = []
    total = 0
    while total < n:
        u = rng.random((4 * n, 2))
        x = u[:, 0] * 50.0 - 25.0
        y = u[:, 1] * 50.0 - 5.0
        yc, _ = arch(x)
        keep = np.abs(y - yc) < band
        pts.append(np.stack([x[keep], y[keep]], 1))
        total += int(keep.sum())
    xy = np.concatenate(pts, 0)[:n]
    x, y = xy[:, 0], xy[:, 1]
    z, zx, zy = height_field(x, y, centers, amp, width, base)
    nrm = np.stack([-zx, -zy, np.ones_like(z)], 1)
    nrm = nrm / np.sqrt((nrm * nrm).sum(1, keepdims=True))
    return np.stack([x, y, z], 1), nrm


def quat_to_matrix(q):
    """단위 사원수 (w,x,y,z) → 회전 행렬 (사칙연산만)."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def unit_quat(rng):
    """균등 난수 4개로 만든 정규화 사원수 (w ≥ 0). 균등 분포는 아니지만 결정적입니다."""
    q = rng.random(4) * 2.0 - 1.0
    q = q / np.sqrt((q * q).sum())
    return -q if q[0] < 0 else q


def tooth_centers(xs, offset):
    out = []
    for x in xs:
        yc, _ = arch(x)
        out.append((x, yc + offset))
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n', type=int, default=2500, help='턱마다 점 개수 (학습 설정 2,500)')
    ap.add_argument('--K', type=int, default=2, help='시작 자세 개수')
    a = ap.parse_args()
    rng = np.random.Generator(np.random.PCG64(a.seed))

    xs = [-22.0, -17.0, -12.0, -7.5, -3.0, 3.0, 7.5, 12.0, 17.0, 22.0]
    lp, ln = jaw_surface(rng, a.n, tooth_centers(xs, 0.5), [4.0, 4.5, 3.5, 3.0, 2.5, 2.5, 3.0, 3.5, 4.5, 4.0], 2.5, 0.0)
    up, un = jaw_surface(rng, a.n, tooth_centers([x + 1.5 for x in xs], -0.5),
                         [3.5, 4.0, 4.0, 3.0, 2.0, 2.0, 3.0, 4.0, 4.0, 3.5], 2.8, 0.0)
    # 상악: 둔덕이 아래를 향하도록 z 뒤집기(y축 기준 180° 회전), 교합 위치 위 9 mm → 임의 강체 변환
    flip = np.diag([-1.0, 1.0, -1.0])
    up = up @ flip.T + np.array([0.0, 0.0, 9.0])
    un = un @ flip.T
    R = quat_to_matrix(unit_quat(rng))
    t = (rng.random(3) * 2.0 - 1.0) * 20.0
    up = up @ R.T + t
    un = un @ R.T

    init = np.zeros((a.K, 2, 7))
    for k in range(a.K):
        for p in range(2):
            init[k, p, :3] = rng.random(3) * 2.0 - 1.0
            init[k, p, 3:] = unit_quat(rng)

    q = lambda v: np.round(v * 1024.0) / 1024.0      # 1/1024 mm 격자
    files = {'lower_points': q(lp), 'lower_normals': ln, 'upper_points': q(up), 'upper_normals': un, 'initial': init}
    os.makedirs(a.out, exist_ok=True)
    meta = {'generator': 'GARF/torchscript/make_synth_sample.py', 'version': VERSION, 'seed': a.seed, 'n': a.n, 'K': a.K,
            'synthetic': True, 'note': '환자 자료 아님. 장치·플랫폼 간 수치 대조용', 'sha256': {}}
    for name, arr in files.items():
        path = os.path.join(a.out, f'{name}.f32')
        arr.astype('<f4').tofile(path)
        meta['sha256'][name] = sha256(path)
        assert np.isfinite(arr).all()
    meta['sha256_all'] = hashlib.sha256(''.join(meta['sha256'][k] for k in files).encode()).hexdigest()
    with open(os.path.join(a.out, 'sample.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f'saved {a.out}  sha256_all {meta["sha256_all"]}')
    for k, v in meta['sha256'].items():
        print(f'  {k:14s} {v}')


if __name__ == '__main__':
    main()
