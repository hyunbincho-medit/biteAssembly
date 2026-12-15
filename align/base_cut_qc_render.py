"""전체 적용 결과 육안 점검 렌더 (sap 환경).

base_cut_params.csv를 base_cut_apply.cut_mask로 원본 좌표에 그대로 적용해 렌더합니다(로더 검증 겸용).
화면 방향만 정렬 행렬(align_transforms_all.csv)을 씁니다.
세트당 [정면 | 측면], 남김: 상악 파랑/하악 빨강(치아는 밝게), 제거: 회색, 제거된 치아 라벨: 노랑.
그룹별로 10세트씩 묶은 시트 PNG를 만듭니다: {out}/{group}_{k}.png

실행:
    /home/hbcho/miniconda3/envs/sap/bin/python -I base_cut_qc_render.py --pick-csv X --cache-dir Y --out-dir Z
    (pick-csv: set, group 열. 디코딩 캐시는 미리 만들어 둘 것)
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_cut_apply import cut_mask  # noqa: E402
from base_cut_compare import LIGHT  # noqa: E402
from base_cut_pilot import BASE, BLUE, GREY, MC, RED, H, W, png, render, vnormals  # noqa: E402

def one(args):
    s, row, M, cache_dir = args
    z = np.load(os.path.join(cache_dir, s + '.npz'))
    sg = np.load(os.path.join(cache_dir, 'seg', s + '.npz'))
    R, t = M[:3, :3], M[:3, 3]
    ms = []
    for pose, col in (('upper', BLUE), ('lower', RED)):
        v0 = z[pose + '_v'].astype(np.float64); f = z[pose + '_f'].astype(np.int64)
        keep = cut_mask(v0, row, pose)
        v = v0 @ R.T + t
        c = np.where((sg[pose + '_fdi'] > 0)[:, None], LIGHT[pose], col).astype(float)
        c[~keep] = GREY
        c[~keep & (sg[pose + '_fdi'] > 0)] = (255, 220, 0)  # 잘려 나간 치아 라벨 정점: 노랑
        el = np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1).mean()
        ms.append((v, vnormals(v, f), c, el))
    box = np.concatenate([ms[0][0][::20], ms[1][0][::20]])
    a = render(ms, np.array([0, 0.15, 1.0]), np.array([0, 1.0, 0]), box)
    b = render(ms, np.array([1.0, 0.15, 0.2]), np.array([0, 1.0, 0]), box)
    return s, np.concatenate([a, np.full((H, 3, 3), 120, np.uint8), b], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pick-csv', required=True)
    ap.add_argument('--params', default=os.path.join(BASE, 'data', 'eda_out', 'clean_all', 'base_cut_params.csv'))
    ap.add_argument('--transforms', default=os.path.join(BASE, 'data', 'eda_out', 'clean_all', 'align_transforms_all.csv'))
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pick = pd.read_csv(a.pick_csv, encoding='utf-8-sig')
    P = pd.read_csv(a.params, encoding='utf-8-sig').set_index('set')
    T = pd.read_csv(a.transforms, encoding='utf-8-sig').set_index('set')
    sets = list(dict.fromkeys(pick['set']))
    jobs = []
    for s in sets:
        M = T.loc[s, MC].to_numpy(float).reshape(4, 4) if T.loc[s, 'status'] in ('ok', '확인 필요') else np.eye(4)
        jobs.append((s, P.loc[s].to_dict(), M, a.cache_dir))
    with Pool(6) as p:
        imgs = dict(p.map(one, jobs))
    rows = []
    for g, d in pick.groupby('group', sort=False):
        ss = list(d['set'])
        for k in range(0, len(ss), 10):
            part = ss[k:k + 10]
            sheet = np.concatenate([np.concatenate([imgs[s], np.full((3, imgs[s].shape[1], 3), 60, np.uint8)])
                                    for s in part])
            name = '%s_%d.png' % (g, k // 10)
            png(os.path.join(a.out_dir, name), sheet)
            rows += [{'sheet': name, 'row': i + 1, 'set': s, 'group': g} for i, s in enumerate(part)]
    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, 'sheet_index.csv'), index=False, encoding='utf-8-sig')
    print('sheets', len(set(r['sheet'] for r in rows)), 'sets', len(sets))


if __name__ == '__main__':
    main()
