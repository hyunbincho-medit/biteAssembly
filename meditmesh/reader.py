"""meditMesh 파일을 numpy 배열로 읽는 함수.

좌표: 파일의 xform을 적용한 좌표가 GT 교합 상태입니다(단위 mm). 기본값으로 xform을 적용합니다.
경로: 레포 루트 기준 `data/` 아래를 기본값으로 씁니다. 다른 위치면 data_root / sets_csv 를 넘기세요.
"""
import csv
import os

import numpy as np

from ._decoder import medit_mesh

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_ROOT = os.path.join(REPO_ROOT, 'data', 'Scan for Labs Scan data', 'MED-95-202611-20005828')
DEFAULT_SETS_CSV = os.path.join(REPO_ROOT, 'data', 'eda_out', 'clean_all', 'training_sets.csv')

JAWS = {'upper': 'upper_file', 'lower': 'lower_file', 'occlusion': 'occlusion_file'}


def read_entity(path, index=0):
    """디코더가 돌려주는 원본 entity(dict). 정점·면은 튜플 그대로입니다."""
    with open(path, 'rb') as fp:
        entities = medit_mesh.read_triangle_mesh_entities(fp.read())
    if not entities:
        raise ValueError(f'메쉬 entity가 없습니다: {path}')
    return entities[index]


def load_mesh(path, apply_xform=True, return_xform=False):
    """meditMesh 파일 하나를 읽습니다.

    반환: v (N,3) float64 [mm], f (M,3) int64
          return_xform=True 이면 (v, f, M) — M은 4x4 float64 xform 행렬
    apply_xform=False 이면 파일에 저장된 원래 정점 좌표를 돌려줍니다.
    """
    e = read_entity(path)
    v = np.asarray(e['vertices'], np.float64).reshape(-1, 3)
    f = np.asarray(e['faces'], np.int64).reshape(-1, 3)
    M = np.asarray(e['xform'], np.float64).reshape(4, 4)
    if apply_xform:
        v = v @ M[:3, :3].T + M[:3, 3]
    return (v, f, M) if return_xform else (v, f)


_sets_cache = {}


def _set_rows(sets_csv):
    if sets_csv not in _sets_cache:
        with open(sets_csv, encoding='utf-8-sig') as fp:
            _sets_cache[sets_csv] = {r['set']: r for r in csv.DictReader(fp)}
    return _sets_cache[sets_csv]


def load_set(set_name, jaws=('upper', 'lower', 'occlusion'), data_root=DEFAULT_DATA_ROOT,
             sets_csv=DEFAULT_SETS_CSV, apply_xform=True):
    """세트 하나의 메쉬를 읽습니다.

    파일 이름은 training_sets.csv의 upper_file / lower_file / occlusion_file 열을 그대로 씁니다
    (상하악 레이블이 바뀐 세트도 이 열에 올바른 파일이 들어 있음).
    반환: {'upper': (v, f), 'lower': (v, f), 'occlusion': (v, f)} 중 jaws에 지정한 것
    """
    rows = _set_rows(sets_csv)
    if set_name not in rows:
        raise KeyError(f'{set_name} 이(가) {os.path.basename(sets_csv)}에 없습니다 (제외 세트일 수 있음)')
    row = rows[set_name]
    out = {}
    for jaw in jaws:
        out[jaw] = load_mesh(os.path.join(data_root, set_name, row[JAWS[jaw]]), apply_xform=apply_xform)
    return out
