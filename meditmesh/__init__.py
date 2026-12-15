"""meditMesh 파일 읽기.

    from meditmesh import load_mesh, load_set
    v, f = load_mesh(path)                  # xform 적용 좌표 (mm)
    s = load_set('set_0001_case132878714')  # 상악·하악·교합 한 번에

디코더(`_decoder/`)는 medit-platform/python-mesh-decoder 를 복사한 것입니다. 출처는 `_decoder/__init__.py` 참고.
"""
from .reader import DEFAULT_DATA_ROOT, DEFAULT_SETS_CSV, read_entity, load_mesh, load_set

__all__ = ['DEFAULT_DATA_ROOT', 'DEFAULT_SETS_CSV', 'read_entity', 'load_mesh', 'load_set']
