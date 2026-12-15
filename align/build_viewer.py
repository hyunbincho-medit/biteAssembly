"""3단계: 정렬 전후 비교 HTML 만들기 (sap 환경에서 실행: open3d, pandas 필요)

- 세트별: 왼쪽 정렬 전(xform 적용 좌표), 오른쪽 정렬 후. 두 화면의 카메라 방향이 함께 움직입니다.
- 정렬 후 화면에는 기준 메쉬(modelitem-upper/lower)를 반투명으로 겹쳐 보여줍니다.
- 전체 겹쳐보기: 100세트의 점 샘플을 한 화면에 겹쳐 정렬 전후를 비교합니다.
- 메쉬는 표시용으로 face 수를 줄여 HTML 하나에 넣습니다.
- 속도: 세트별 face 줄이기를 여러 프로세스로 병렬 처리하고, 결과를 cache/packed/에 저장합니다.
  정렬 행렬은 브라우저에서 적용하므로, 원본 파일명과 목표 face 수가 같으면 다음 빌드에서 재사용합니다.

실행:
    /home/hbcho/miniconda3/envs/sap/bin/python build_viewer.py
"""
import argparse
import base64
import json
import os
import time
import zlib
from multiprocessing import Pool

import numpy as np
import open3d as o3d
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
LIB = os.path.join(BASE, 'docs', 'eda_out', 'clean_all', 'viewer')
TARGET = {'upper': 10000, 'lower': 10000, 'occ': 6000, 'ref': 8000}


def pack(v, f, target):
    if f.shape[1] == 4:  # VTK 셀 형식 [3, a, b, c]
        f = f[:, 1:]
    f = np.ascontiguousarray(f, np.int32)
    m =o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v.astype(np.float64)), o3d.utility.Vector3iVector(f))
    if len(f) > target:
        m = m.simplify_quadric_decimation(target)
    m.remove_unreferenced_vertices()
    v = np.asarray(m.vertices, np.float32)
    f = np.asarray(m.triangles, np.uint32)
    lo, hi = v.min(0), v.max(0)
    s = np.maximum(hi - lo, 1e-6) / 65535
    q = np.round((v - lo) / s).astype(np.uint16)
    ftype = np.uint16 if len(v) < 65536 else np.uint32
    return {'v': base64.b64encode(q.tobytes()).decode(), 'f': base64.b64encode(f.astype(ftype).tobytes()).decode(),
            'f32': ftype is np.uint32, 's': s.tolist(), 'o': lo.tolist()}


def pack_set(args):
    """세트 하나의 표시용 메쉬 + 겹쳐보기 점. cache/packed/{set}.json에 저장해 재사용."""
    s, cache_dir, n_points = args
    out = os.path.join(cache_dir, 'packed', s + '.json')
    fj = os.path.join(cache_dir, s + '.files.json')
    files = json.load(open(fj, encoding='utf-8')) if os.path.exists(fj) else None
    key = {'files': files, 'target': TARGET, 'points': n_points}
    if files is not None and os.path.exists(out):
        d = json.load(open(out, encoding='utf-8'))
        if d.get('key') == key:
            return s, d, 'cached'
    z = np.load(os.path.join(cache_dir, s + '.npz'))
    meshes = {k: pack(z[k + '_v'], z[k + '_f'], TARGET[k]) for k in ('upper', 'lower', 'occ')}
    rng = np.random.default_rng(zlib.crc32(s.encode()))  # 세트마다 고정된 시드
    pts = np.concatenate([z[k + '_v'][rng.choice(len(z[k + '_v']), min(n_points, len(z[k + '_v'])), replace=False)]
                          for k in ('upper', 'lower')]).astype(np.float32)
    d = {'key': key, 'm': meshes, 'pts': base64.b64encode(pts.tobytes()).decode()}
    if files is not None:
        json.dump(d, open(out, 'w', encoding='utf-8'))
    return s, d, 'packed'


def mat(row, key):
    return [float(row['%s_m%d%d' % (key, i, j)]) for i in range(4) for j in range(4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=os.path.join(BASE, 'docs', 'eda_out', 'align_sample'))
    ap.add_argument('--cache-dir', default=os.path.join(HERE, 'cache'))
    ap.add_argument('--points', type=int, default=800, help='겹쳐보기용 점 수 (악궁당)')
    ap.add_argument('--workers', type=int, default=8, help='face 줄이기 병렬 프로세스 수')
    ap.add_argument('--out-name', default='viewer_align_sample.html', help='out-dir 안에 만들 HTML 파일 이름')
    a = ap.parse_args()

    t0 = time.time()
    d = pd.read_csv(os.path.join(a.out_dir, 'align_transforms.csv'), encoding='utf-8-sig')
    d = d[d.status != 'error']
    os.makedirs(os.path.join(a.cache_dir, 'packed'), exist_ok=True)
    packed, n_cached = {}, 0
    with Pool(a.workers) as p:
        for i, (s_, pk, st) in enumerate(p.imap_unordered(pack_set, [(s_, a.cache_dir, a.points) for s_ in d['set']])):
            packed[s_] = pk
            n_cached += st == 'cached'
            print('[%d/%d] %s %s' % (i + 1, len(d), s_, st), flush=True)
    sets = []
    for _, r in d.iterrows():
        pk = packed[r['set']]
        sets.append({
            'name': r['set'], 'swap': bool(r['swap_upper_lower']),
            'flip': bool(r.get('orientation_flipped', False)), 'status': r['status'],
            'rot': float(r['rot_diff_deg']), 'trans': float(r['trans_diff_mm']),
            'sl': float(r['score_lower']), 'su': float(r['score_upper']),
            'partial': bool(r['partial_lower'] or r['partial_upper']),
            'Ml': mat(r, 'lower'), 'Mu': mat(r, 'upper'), 'm': pk['m'], 'pts': pk['pts'],
        })
    print('메쉬 준비 %.1fs (재사용 %d / 새로 %d)' % (time.time() - t0, n_cached, len(d) - n_cached), flush=True)
    ref = {}
    for pose in ('upper', 'lower'):
        z = np.load(os.path.join(a.cache_dir, 'ref_%s.npz' % pose))
        ref[pose] = pack(z['v'], z['f'], TARGET['ref'])

    html = open(os.path.join(HERE, 'viewer_template.html'), encoding='utf-8').read()
    html = html.replace('__THREE__', open(os.path.join(LIB, 'three.min.js'), encoding='utf-8').read())
    html = html.replace('__ORBIT__', open(os.path.join(LIB, 'OrbitControls.js'), encoding='utf-8').read())
    html = html.replace('__DATA__', json.dumps({'sets': sets, 'ref': ref}))
    out = os.path.join(a.out_dir, a.out_name)
    open(out, 'w', encoding='utf-8').write(html)
    print('saved', out, '%.1f MB, 전체 %.1fs' % (os.path.getsize(out) / 1e6, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
