"""전처리한 점(data/points/v1/)을 브라우저에서 확인하는 3D 뷰어 서버.

실행 (레포 루트에서, bite 환경):
    python -m bitedata.viewer [--port 8765]
접속: 서버는 127.0.0.1에만 열립니다. PC에서 SSH 터널을 연 뒤 브라우저로 엽니다.
    ssh -N -L 8765:localhost:8765 hbcho@10.100.16.47      # VS Code Remote-SSH라면 PORTS 탭이 자동으로 잡아 줌
    http://localhost:8765

보기
- GT 좌표: 저장된 상악·하악 점(원본/base 컷), 컷으로 잘려 나가는 점(회색), 법선, 원본 메쉬 겹쳐 보기
- 모델 입력: bitedata.poses.sample_pair와 pose_rng(세트, seed)로 만든 고정 입력 자세 (검증/테스트 평가와 같은 입력).
  '정답 적용'을 켜면 정답 변환으로 상악을 하악 쪽으로 옮겨 다시 맞붙입니다. 표시 단위는 mm(입력 좌표 × scale).
- 학습 결과: {모델}/runs/LOG/{exp}의 검증 epoch별 예측(pred/val_epoch_XXXX.csv)과 runs/eval/의 평가 CSV를 읽어
  하악(빨강)·정답 상악(파랑)·예측 상악(초록)을 겹쳐 봅니다. 세트는 RMSE 큰 순.
"""
import argparse
import glob
import json
import os
import struct
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from . import CLEAN_DIR, POINTS_DIR, REPO_ROOT, SCALE_MM, SPLIT_CSV
from .poses import pose_rng, sample_pair, stored_in_pose

sys.path.insert(0, os.path.join(REPO_ROOT, 'align'))
from base_cut_apply import cut_mask  # noqa: E402

from meditmesh import DEFAULT_DATA_ROOT, load_set  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, 'viewer')
JAWS = ('upper', 'lower')


def build_index(points_dir):
    split = pd.read_csv(SPLIT_CSV, encoding='utf-8-sig').set_index('set')
    params = pd.read_csv(os.path.join(CLEAN_DIR, 'base_cut_params.csv'), encoding='utf-8-sig').set_index('set')
    man_path = os.path.join(points_dir, 'manifest.csv')
    man = pd.read_csv(man_path, encoding='utf-8-sig').set_index('set') if os.path.exists(man_path) else None
    rows = []
    for s, r in split.iterrows():
        d = {'set': s, 'split': r['split'], 'pen': bool(r['pen_candidate']), 'flip': bool(r['orientation_flipped']),
             'has': os.path.exists(os.path.join(points_dir, s + '.npz'))}
        for j in JAWS:
            d[j + '_method'] = params.at[s, j + '_method']
            if man is not None and s in man.index:
                d[j + '_keep'] = float(man.at[s, j + '_cut_keep'])
                d[j + '_nv'] = int(man.at[s, j + '_nv'])
        rows.append(d)
    return rows, params


def pack(meta, arrays):
    """[u32 JSON 길이][JSON][0 채움][float32 배열들]. meta['arrays']에 이름·오프셋·개수를 적음."""
    meta = dict(meta, arrays={})
    blobs, off = [], 0
    for k, a in arrays.items():
        b = np.ascontiguousarray(a, dtype=np.float32).tobytes()
        meta['arrays'][k] = {'offset': off, 'n': len(b) // 4}
        blobs.append(b)
        off += len(b)
    js = json.dumps(meta, ensure_ascii=False).encode('utf-8')
    pad = (-(4 + len(js))) % 4
    return struct.pack('<I', len(js) + pad) + js + b' ' * pad + b''.join(blobs)


def points_gt(srv, s):
    z = np.load(os.path.join(srv.points_dir, s + '.npz'))
    row = srv.params.loc[s]
    arrs = {}
    for j in JAWS:
        for ver in ('full', 'cut'):
            arrs[f'{j}_{ver}_p'] = z[f'{j}_{ver}_p']
            arrs[f'{j}_{ver}_n'] = z[f'{j}_{ver}_n']
        # 원본 점 중 컷 규칙으로 잘려 나가는 점 (컷 버전과 원본 버전은 따로 뽑았으므로 원본 점에 규칙을 다시 적용)
        arrs[f'{j}_removed_p'] = z[f'{j}_full_p'][~cut_mask(z[f'{j}_full_p'], row, j)]
    return pack({'mode': 'gt', 'set': s}, arrs)


def points_input(srv, s, q):
    z = np.load(os.path.join(srv.points_dir, s + '.npz'))
    seed = int(q.get('seed', 0))
    ver = q.get('ver', 'full')
    n = int(q.get('n', 1024))
    rot = q.get('rot', 'so3')
    max_deg = float(q.get('maxdeg', 15.0))
    trans = float(q.get('trans', 10.0))
    rng = pose_rng(s, seed)
    pair = sample_pair(z, rng, n, cut_prob=1.0 if ver == 'cut' else 0.0, rot_mode=rot, max_deg=max_deg,
                       trans_mm=trans, scale=SCALE_MM)
    full = stored_in_pose(z, pair, SCALE_MM)
    T = pair['transform'].astype(np.float64)
    sc = SCALE_MM
    D = np.diag([sc, sc, sc, 1.0])
    arrs = {
        'lower_p': full['ref_points'] * sc, 'lower_n': full['ref_normals'],
        'upper_p': full['src_points'] * sc, 'upper_n': full['src_normals'],
        'upper_gt_p': (full['src_points'] @ T[:3, :3].T + T[:3, 3]) * sc,
        'upper_gt_n': full['src_normals'] @ T[:3, :3].T,
        'lower_sel_p': pair['ref_points'] * sc, 'upper_sel_p': pair['src_points'] * sc,   # 모델이 실제로 받는 n개 점
        'upper_sel_gt_p': (pair['src_points'].astype(np.float64) @ T[:3, :3].T + T[:3, 3]) * sc,
    }
    R = T[:3, :3]
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    meta = {'mode': 'input', 'set': s, 'seed': seed, 'ver': ver, 'n': n, 'rot': rot, 'scale': sc,
            'rot_deg': ang, 'trans_mm': float(np.linalg.norm(T[:3, 3]) * sc),
            # 원본 메쉬(GT mm)를 표시 좌표로 보내는 행렬 (행 우선 4x4)
            'M_lower': (D @ pair['N_ref']).ravel().tolist(), 'M_upper': (D @ pair['N_src']).ravel().tolist(),
            'M_upper_gt': (D @ pair['N_ref']).ravel().tolist()}
    return pack(meta, arrs)


def mesh(srv, s, jaw):
    v, f = load_set(s, jaws=(jaw,), data_root=srv.data_root)[jaw]
    v = np.asarray(v, np.float32)
    f = np.asarray(f, np.uint32)
    return struct.pack('<II', len(v), len(f)) + v.tobytes() + f.tobytes()


RESULT_COLS = ('set', 'variant', 'rot_err_deg', 'trans_err_mm', 'rmse_mm', 'pred_pen_frac', 'gt_pen_frac',
               'pred_contact_frac', 'gt_contact_frac', 'pred_signed_p01', 'gt_signed_p01')


def find_runs(extra_dirs=()):
    """{모델}/runs/LOG/{exp}/bite_config.json 이 있는 실험 목록. 검증 epoch별 예측과 테스트 평가 CSV를 찾습니다."""
    roots = glob.glob(os.path.join(REPO_ROOT, '*', 'runs')) + list(extra_dirs)
    runs = {}
    for root in roots:
        for cfgp in sorted(glob.glob(os.path.join(root, 'LOG', '*', 'bite_config.json'))):
            log_dir = os.path.dirname(cfgp)
            exp = os.path.basename(log_dir)
            conf = json.load(open(cfgp, encoding='utf-8'))
            monp = os.path.join(log_dir, 'monitor_config.json')
            mon = json.load(open(monp, encoding='utf-8')) if os.path.exists(monp) else {}
            inp = mon.get('input') or conf['bite']
            rel = os.path.relpath(log_dir, REPO_ROOT)
            rid = rel if not rel.startswith('..') else log_dir
            val = sorted(glob.glob(os.path.join(log_dir, 'pred', 'val_epoch_*.csv')))
            tests = sorted(p for p in glob.glob(os.path.join(root, 'eval', exp + '_*.csv')))
            runs[rid] = {
                'id': rid, 'exp': exp, 'model': os.path.basename(os.path.dirname(os.path.abspath(root))),
                'num_points': mon.get('num_points', conf['flags'].get('num_points')),
                'seed': inp.get('pose_seed', 0), 'rot': inp.get('rot_mode', 'so3'),
                'maxdeg': inp.get('max_deg', 15.0), 'trans': inp.get('trans_mm', 10.0),
                'scale': inp.get('scale_mm', SCALE_MM), 'vis_sets': mon.get('vis_sets', []),
                'sources': [{'id': 'val:' + os.path.basename(p)[10:14], 'label': f'검증 epoch {int(os.path.basename(p)[10:14])}',
                             'path': p} for p in val]
                + [{'id': 'test:' + os.path.basename(p), 'label': '평가 ' + os.path.basename(p)[len(exp) + 1:-4], 'path': p}
                   for p in tests],
            }
    return runs


def result_rows(path):
    df = pd.read_csv(path, encoding='utf-8-sig')
    pcols = [f'p{k:02d}' for k in range(16)]
    out = []
    for r in df.to_dict('records'):
        d = {k: (None if isinstance(r.get(k), float) and np.isnan(r[k]) else r.get(k)) for k in RESULT_COLS}
        d['p'] = [float(r[c]) for c in pcols] if all(c in r for c in pcols) else None
        out.append(d)
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        srv = self.server
        try:
            if u.path in ('/', '/index.html'):
                return self.send(200, open(os.path.join(STATIC, 'index.html'), 'rb').read(), 'text/html; charset=utf-8')
            if u.path in ('/three.min.js', '/OrbitControls.js'):
                return self.send(200, open(os.path.join(STATIC, u.path[1:]), 'rb').read(), 'application/javascript')
            if u.path == '/api/sets':
                return self.send(200, json.dumps(srv.index, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')
            if u.path == '/api/runs':
                srv.runs = find_runs(srv.extra_runs)
                body = [{k: v for k, v in r.items()} | {'sources': [{'id': x['id'], 'label': x['label']} for x in r['sources']]}
                        for r in srv.runs.values()]
                return self.send(200, json.dumps(body, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')
            if u.path == '/api/result':
                run = srv.runs.get(q.get('run', ''))
                src = next((x for x in (run or {}).get('sources', []) if x['id'] == q.get('src')), None)
                if src is None:   # 목록에 있는 실험·결과만 받음
                    return self.send(400, b'unknown run/source', 'text/plain')
                return self.send(200, json.dumps(result_rows(src['path']), ensure_ascii=False).encode('utf-8'),
                                 'application/json; charset=utf-8')
            s = q.get('set', '')
            if s not in srv.set_names:   # 목록에 있는 세트 이름만 받음 (경로 조작 방지)
                return self.send(400, b'unknown set', 'text/plain')
            if u.path == '/api/points':
                body = points_input(srv, s, q) if q.get('mode') == 'input' else points_gt(srv, s)
                return self.send(200, body, 'application/octet-stream')
            if u.path == '/api/mesh':
                if q.get('jaw') not in JAWS:
                    return self.send(400, b'bad jaw', 'text/plain')
                return self.send(200, mesh(srv, s, q['jaw']), 'application/octet-stream')
            self.send(404, b'not found', 'text/plain')
        except Exception as ex:
            self.send(500, repr(ex).encode('utf-8'), 'text/plain; charset=utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--points_dir', default=POINTS_DIR)
    ap.add_argument('--data_root', default=DEFAULT_DATA_ROOT)
    ap.add_argument('--runs', action='append', default=[], help='추가로 볼 runs 폴더 (기본: 레포의 {모델}/runs)')
    a = ap.parse_args()
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), H)
    srv.points_dir, srv.data_root = a.points_dir, a.data_root
    srv.index, srv.params = build_index(a.points_dir)
    srv.set_names = {r['set'] for r in srv.index}
    srv.extra_runs = a.runs
    srv.runs = find_runs(a.runs)
    print(f'점: {a.points_dir} ({sum(r["has"] for r in srv.index)}/{len(srv.index)}세트)')
    print(f'서버 주소 http://127.0.0.1:{a.port} (PC에서는 SSH 터널 후 http://localhost:{a.port}, 종료: Ctrl+C)', flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
