"""상하악 뒤바뀜 재분류 결과를 clean_all CSV에 반영 (sap 환경)

근거: eda_out/align_sample/swap_reclassify.csv
  - 'A 레이블 교체'            → 상하악 교체 유지 (label_swap_train.csv)
  - 'B 방향 뒤집힘', '판정 불가' → 사용자 결정(2026-12-09): 모두 B로 간주.
      원래 레이블(upperJaw→upper)로 되돌리고, 방향은 정렬 단계에서 회전으로 보정.
      orientation_flipped.csv에 따로 기록.
원본은 backup_20261209/ 에 복사한 뒤 덮어씁니다.

실행:
    /home/hbcho/miniconda3/envs/sap/bin/python apply_swap_reclass.py
"""
import os
import shutil

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
CA = os.path.join(BASE, 'data', 'eda_out', 'clean_all')
RECLASS = os.path.join(BASE, 'docs', 'eda_out', 'align_sample', 'swap_reclassify.csv')
TAG = '방향 뒤집힘 (원래 레이블 사용, 정렬로 보정)'
NOTE = '재분류 2026-12-09'
ENC = 'utf-8-sig'


def main():
    bak = os.path.join(CA, 'backup_20261209')
    os.makedirs(bak, exist_ok=True)
    for f in ('training_sets.csv', 'label_swap_train.csv', 'exclusion_candidates.csv', 'set_summary.csv'):
        if not os.path.exists(os.path.join(bak, f)):  # 두 번 실행해도 최초 원본을 보존
            shutil.copy2(os.path.join(CA, f), os.path.join(bak, f))

    rc = pd.read_csv(RECLASS, encoding=ENC)
    a_sets = set(rc.loc[rc['판정'] == 'A 레이블 교체', 'set'])
    b_sets = set(rc['set']) - a_sets
    rcx = rc.set_index('set')

    # 1) training_sets.csv: B 세트는 파일을 원래대로 되돌림
    t = pd.read_csv(os.path.join(bak, 'training_sets.csv'), encoding=ENC)
    m = t['set'].isin(b_sets)
    assert t.loc[m, 'swap_upper_lower'].all()
    t.loc[m, ['upper_file', 'lower_file']] = t.loc[m, ['lower_file', 'upper_file']].to_numpy()
    t.loc[m, 'swap_upper_lower'] = False
    t.loc[m, '판정유형'] = TAG
    t['orientation_flipped'] = m
    assert t.loc[m, 'upper_file'].str.contains('upperJaw').all()
    t.to_csv(os.path.join(CA, 'training_sets.csv'), index=False, encoding=ENC)

    # 2) label_swap_train.csv: A 세트만 남김 / orientation_flipped.csv: B 세트
    ls = pd.read_csv(os.path.join(bak, 'label_swap_train.csv'), encoding=ENC)
    ls[ls['set'].isin(a_sets)].to_csv(os.path.join(CA, 'label_swap_train.csv'), index=False, encoding=ENC)
    of = ls[ls['set'].isin(b_sets)].copy()
    of[['upper_file', 'lower_file']] = of[['lower_file', 'upper_file']].to_numpy()
    of['swap_upper_lower'] = False
    of['orientation_flipped'] = True
    of['재분류_판정'] = of['set'].map(rcx['판정'])
    of['재분류_근거'] = of['set'].map(rcx['근거'])
    of['keep정렬_회전각'] = of['set'].map(rcx['keep정렬_회전각'])
    of.to_csv(os.path.join(CA, 'orientation_flipped.csv'), index=False, encoding=ENC)

    # 3) exclusion_candidates.csv / set_summary.csv: 덮어쓰지 않고 재분류 열 추가
    e = pd.read_csv(os.path.join(bak, 'exclusion_candidates.csv'), encoding=ENC)
    e.loc[e['set'].isin(b_sets), 'user_judgment'] = TAG
    e[NOTE] = e['set'].map(rcx['판정'])
    e.to_csv(os.path.join(CA, 'exclusion_candidates.csv'), index=False, encoding=ENC)
    s = pd.read_csv(os.path.join(bak, 'set_summary.csv'), encoding=ENC)
    s[NOTE] = s['set'].map(rcx['판정'])
    s.to_csv(os.path.join(CA, 'set_summary.csv'), index=False, encoding=ENC)

    print('A(교체 유지) %d, B(원래 레이블) %d' % (len(a_sets), len(b_sets)))
    print('training_sets:', len(t), t['판정유형'].value_counts().to_dict(), 'swap=True', int(t['swap_upper_lower'].sum()))
    print('exclusion_candidates user_judgment:', e['user_judgment'].value_counts().to_dict())


if __name__ == '__main__':
    main()
