"""2단계: 스캔 방향 정렬 (align 환경에서 실행)

ai-modules의 정렬 모델(inference_align_model)을 사용합니다.
- 세트마다 하악(pose='lower')과 상악(pose='upper')의 정렬 행렬을 각각 구합니다.
- 세 메쉬(상악·하악·bite)에는 하악 기준 행렬 M_lower 하나를 똑같이 적용합니다.
  메쉬마다 따로 정렬하면 세트 안의 정합 상태(GT)가 깨지기 때문입니다.
- 품질 확인: M_lower와 M_upper의 회전 각도 차이, 세트 중심에서의 이동 거리 차이를 기록합니다.
- 정렬된 메쉬는 저장하지 않고 행렬만 align_transforms.csv에 저장합니다.

실행:
    /home/hbcho/miniconda3/envs/align/bin/python align_sample.py
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)


def rot_angle_deg(Ra, Rb):
    """두 회전 행렬 사이의 각도(도)."""
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ai-modules', default='/mnt/d/repo_AI/ai-modules')
    ap.add_argument('--out-dir', default=os.path.join(BASE, 'docs', 'eda_out', 'align_sample'))
    ap.add_argument('--cache-dir', default=os.path.join(HERE, 'cache'))
    ap.add_argument('--sample-csv', default=None, help='정렬할 세트 목록 (기본: out-dir/sample_sets.csv)')
    ap.add_argument('--rot-thresh', type=float, default=10.0, help='상하악 회전 차이(도)가 이보다 크면 확인 필요')
    ap.add_argument('--trans-thresh', type=float, default=5.0, help='상하악 이동 차이(mm)가 이보다 크면 확인 필요')
    a = ap.parse_args()

    sys.path.insert(0, a.ai_modules)
    from modules.alignement.predict import inference_align_model, get_refmesh, is_partial_mesh
    from trainer import vtk_utils

    # 기준 메쉬를 시각화용으로 캐시에 저장
    for pose in ('upper', 'lower'):
        rv, rf = vtk_utils.vtk_2_vf(get_refmesh(pose))
        np.savez(os.path.join(a.cache_dir, 'ref_%s.npz' % pose), v=np.asarray(rv, np.float32), f=np.asarray(rf, np.int32))

    with open(a.sample_csv or os.path.join(a.out_dir, 'sample_sets.csv'), encoding='utf-8-sig', newline='') as f:
        sample = list(csv.DictReader(f))

    m_cols = ['m%d%d' % (i, j) for i in range(4) for j in range(4)]
    cols = (['set', 'swap_upper_lower', 'orientation_flipped', 'status', 'rot_diff_deg', 'trans_diff_mm',
             'score_lower', 'score_upper', 'partial_lower', 'partial_upper', 'sec']
            + ['lower_' + c for c in m_cols] + ['upper_' + c for c in m_cols] + ['error'])
    out_rows = []
    for i, row in enumerate(sample):
        s = row['set']
        rec = {'set': s, 'swap_upper_lower': row['swap_upper_lower'],
               'orientation_flipped': row.get('orientation_flipped', 'False')}
        try:
            t0 = time.time()
            z = np.load(os.path.join(a.cache_dir, s + '.npz'))
            mats, scores, partial = {}, {}, {}
            for pose in ('lower', 'upper'):
                pd = vtk_utils.reconstruct_polydata(z[pose + '_v'], z[pose + '_f'].astype(np.int64))
                _, M, _, all_scores = inference_align_model(pd, pose, return_score=True)
                mats[pose] = np.asarray(M, dtype=np.float64)
                scores[pose] = float(np.max(all_scores)) if len(all_scores) else float('nan')
                partial[pose] = bool(is_partial_mesh(pd))
            Ml, Mu = mats['lower'], mats['upper']
            c = np.concatenate([z['lower_v'], z['upper_v']]).mean(0)
            ch = np.r_[c, 1.0]
            rot = rot_angle_deg(Ml[:3, :3], Mu[:3, :3])
            trans = float(np.linalg.norm((Ml @ ch)[:3] - (Mu @ ch)[:3]))
            rec.update(rot_diff_deg=round(rot, 3), trans_diff_mm=round(trans, 3),
                       score_lower=round(scores['lower'], 4), score_upper=round(scores['upper'], 4),
                       partial_lower=partial['lower'], partial_upper=partial['upper'],
                       status='확인 필요' if (rot > a.rot_thresh or trans > a.trans_thresh) else 'ok',
                       sec=round(time.time() - t0, 2))
            for k, M in (('lower', Ml), ('upper', Mu)):
                for c_, val in zip(m_cols, M.reshape(-1)):
                    rec[k + '_' + c_] = repr(float(val))
        except Exception as ex:  # 한 세트가 실패해도 나머지는 계속 진행
            rec.update(status='error', error=repr(ex)[:300])
        out_rows.append(rec)
        print('[%d/%d] %s %s rot=%s trans=%s' % (i + 1, len(sample), s, rec.get('status'),
                                                 rec.get('rot_diff_deg'), rec.get('trans_diff_mm')), flush=True)

    path = os.path.join(a.out_dir, 'align_transforms.csv')
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)
    print('saved', path, flush=True)


if __name__ == '__main__':
    main()
