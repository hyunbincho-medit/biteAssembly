"""상하악 뒤바뀜 세트 재분류 (align 환경에서 실행)

upper_cy < lower_cy(상악 파일이 하악 파일보다 아래)인 세트는 두 경우가 섞여 있습니다.
  A. 레이블 교체   : 파일 이름이 바뀜. 원래 lowerJaw 파일이 해부학적 상악.
  B. 방향 뒤집힘   : 레이블은 맞고 좌표 전체가 위아래로 뒤집힘.
"정렬 후 상악이 위인가" 같은 기하 조건은 두 경우를 구분하지 못합니다
(어느 쪽을 하악으로 정렬해도 맞물린 상대가 위로 오기 때문).
그래서 정렬 모델의 해부학적 적합도로 판정합니다.

세트마다 원래 파일 두 개(U0 = 원래 upperJaw, L0 = 원래 lowerJaw)를
pose='upper', 'lower'로 각각 정렬해 4개의 (행렬, 점수)를 얻고 두 가설을 비교합니다.
  keep (원래 레이블 유지 = B) : U0→upper, L0→lower
  swap (레이블 교체   = A)    : L0→upper, U0→lower
가설별 지표: 점수 합, 상하악 행렬 회전 차이.

대조군: sample_sets.csv의 일반 세트(레이블이 맞는 세트)로 판별력을 확인합니다.
결과: eda_out/align_sample/swap_classify.csv

실행:
    /home/hbcho/miniconda3/envs/align/bin/python classify_swap.py
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)


def rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ai-modules', default='/mnt/d/repo_AI/ai-modules')
    ap.add_argument('--swap-csv', default=os.path.join(BASE, 'data', 'eda_out', 'clean_all', 'label_swap_train.csv'))
    ap.add_argument('--sample-csv', default=os.path.join(BASE, 'docs', 'eda_out', 'align_sample', 'sample_sets.csv'))
    ap.add_argument('--extra-csv', default='', help='추가로 판정할 세트 목록 (set 열)')
    ap.add_argument('--extra-group', default='extra')
    ap.add_argument('--out', default=os.path.join(BASE, 'docs', 'eda_out', 'align_sample', 'swap_classify.csv'))
    ap.add_argument('--cache-dir', default=os.path.join(HERE, 'cache'))
    a = ap.parse_args()

    sys.path.insert(0, a.ai_modules)
    from modules.alignement.predict import inference_align_model, is_partial_mesh
    from trainer import vtk_utils

    # 빈 문자열('')을 주면 해당 목록은 건너뜀
    jobs = []  # (set, group)
    seen = set()
    for path, group, cond in ((a.swap_csv, 'swap_suspect', None),
                              (a.sample_csv, 'control', lambda r: r['swap_upper_lower'] != 'True'
                               and r.get('orientation_flipped', 'False') != 'True'),
                              (a.extra_csv, a.extra_group, None)):
        if not path:
            continue
        with open(path, encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                if r['set'] not in seen and (cond is None or cond(r)):
                    jobs.append((r['set'], group))
                    seen.add(r['set'])

    m_cols = ['m%d%d' % (i, j) for i in range(4) for j in range(4)]
    cols = (['set', 'group', 'partial_U0', 'partial_L0',
             's_U0_upper', 's_L0_lower', 's_L0_upper', 's_U0_lower',
             'keep_score', 'swap_score', 'keep_rot', 'swap_rot', 'sec']
            + ['keepMl_' + c for c in m_cols] + ['swapMl_' + c for c in m_cols] + ['error'])
    rows = []
    for i, (s, g) in enumerate(jobs):
        rec = {'set': s, 'group': g}
        try:
            t0 = time.time()
            z = np.load(os.path.join(a.cache_dir, s + '.npz'))
            # 캐시 옆 파일명 기록으로 원래 upperJaw/lowerJaw가 어느 키에 들어 있는지 판단
            files = json.load(open(os.path.join(a.cache_dir, s + '.files.json'), encoding='utf-8'))
            U0, L0 = ('upper', 'lower') if 'upperJaw' in files['upper'] else ('lower', 'upper')
            assert 'upperJaw' in files[U0] and 'lowerJaw' in files[L0], files
            pd_ = {n: vtk_utils.reconstruct_polydata(z[k + '_v'], z[k + '_f'].astype(np.int64))
                   for n, k in (('U0', U0), ('L0', L0))}
            M, S = {}, {}
            for n in ('U0', 'L0'):
                for pose in ('upper', 'lower'):
                    _, m, _, sc = inference_align_model(pd_[n], pose, return_score=True)
                    M[n, pose] = np.asarray(m, np.float64)
                    S[n, pose] = float(np.max(sc)) if len(sc) else float('nan')
            rec.update(partial_U0=bool(is_partial_mesh(pd_['U0'])), partial_L0=bool(is_partial_mesh(pd_['L0'])),
                       s_U0_upper=round(S['U0', 'upper'], 4), s_L0_lower=round(S['L0', 'lower'], 4),
                       s_L0_upper=round(S['L0', 'upper'], 4), s_U0_lower=round(S['U0', 'lower'], 4),
                       keep_score=round(S['U0', 'upper'] + S['L0', 'lower'], 4),
                       swap_score=round(S['L0', 'upper'] + S['U0', 'lower'], 4),
                       keep_rot=round(rot_angle_deg(M['U0', 'upper'][:3, :3], M['L0', 'lower'][:3, :3]), 2),
                       swap_rot=round(rot_angle_deg(M['L0', 'upper'][:3, :3], M['U0', 'lower'][:3, :3]), 2),
                       sec=round(time.time() - t0, 2))
            for pre, m in (('keepMl_', M['L0', 'lower']), ('swapMl_', M['U0', 'lower'])):
                for c, v in zip(m_cols, m.reshape(-1)):
                    rec[pre + c] = repr(float(v))
        except Exception as ex:
            rec['error'] = repr(ex)[:300]
        rows.append(rec)
        print('[%d/%d] %s %s keep=%s/%s swap=%s/%s' % (i + 1, len(jobs), g, s, rec.get('keep_score'), rec.get('keep_rot'),
                                                    rec.get('swap_score'), rec.get('swap_rot')), flush=True)

    with open(a.out, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print('saved', a.out, flush=True)


if __name__ == '__main__':
    main()
