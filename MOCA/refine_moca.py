"""T-014: MOCA 답 K개에 접촉 기반 후처리(refine/apply_garf.py)를 그대로 적용합니다.

apply_garf.py는 GARF/runs 아래 답 파일을 읽고 full만 다룹니다. 여기서는 원본을 고치지 않고
 - 답 위치를 MOCA/runs/refine_src로 바꾸고
 - --variant cut이면 세트별 처리 함수(run)만 cut 점을 쓰는 같은 내용의 함수로 바꿔 부릅니다.
먼저 eval_bite.py --n_samples K --save_samples 로 답을 저장합니다. config 이름은 s{steps}, cut 답은 exp 이름 끝에 _cut입니다.
입력 설정은 apply_garf.py의 기본값(pose_seed 0, 2,500점)이며 eval_bite.py와 같습니다.
사용: python MOCA/refine_moca.py [--variant cut] --exp_name e003_ft_k10[_cut] --subset val --configs s10 --out ...
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import refine.apply_garf as ag  # noqa: E402
from bitedata import refine as rf  # noqa: E402
from bitedata.metrics import evaluate_pair  # noqa: E402
from bitedata.poses import pose_rng, sample_pair, stored_in_pose  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

ag.GARF_RUNS = os.path.join(ROOT, 'MOCA', 'runs', 'refine_src')
# T-014 추가 설정 (apply_garf.SETTINGS에 더하기만 함; 기존 이름의 값은 그대로)
EXTRA_SETTINGS = {
    'w07_a15_le': {'sigma': 0.7, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.00025, 'lam_r': 0.25},   # 출발점 유지 ⅛
    'w07_a15_l0': {'sigma': 0.7, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.0, 'lam_r': 0.0},        # 출발점 유지 없음
    'w06_a15_lq': {'sigma': 0.6, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.0005, 'lam_r': 0.5},
    'w08_a20_lq': {'sigma': 0.8, 'sigma0': 2.0, 'band': 4.0, 'lam_t': 0.0005, 'lam_r': 0.5},
    'w07_a20_lq': {'sigma': 0.7, 'sigma0': 2.0, 'band': 4.0, 'lam_t': 0.0005, 'lam_r': 0.5},
    'w07_a15_l0_i60': {'sigma': 0.7, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.0, 'lam_r': 0.0, 'iters': 60},
    'w05_a15_l0': {'sigma': 0.5, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.0, 'lam_r': 0.0},
    'w10_a15_l0': {'sigma': 1.0, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.0, 'lam_r': 0.0},
    'w07_a10_l0': {'sigma': 0.7, 'sigma0': 1.0, 'band': 2.5, 'lam_t': 0.0, 'lam_r': 0.0},
    'w07_a20_l0': {'sigma': 0.7, 'sigma0': 2.0, 'band': 4.0, 'lam_t': 0.0, 'lam_r': 0.0},
}
for _k, _v in EXTRA_SETTINGS.items():
    assert _k not in ag.SETTINGS, _k
    ag.SETTINGS[_k] = _v
VARIANT = 'full'


def run_variant(job):
    """apply_garf.run과 같은 처리. 버전(full/cut)만 VARIANT로 정합니다 (cut_prob 1.0 = eval_bite.py cut과 같은 입력)."""
    name, Ts_by_cfg = job
    inp, num_points, settings = ag.G['inp'], ag.G['num_points'], ag.G['settings']
    sc = inp['scale_mm']
    z = np.load(os.path.join(inp['points_dir'], name + '.npz'))
    pair = sample_pair(z, pose_rng(name, inp['pose_seed']), num_points, cut_prob=1.0 if VARIANT == 'cut' else 0.0,
                       rot_mode=inp['rot_mode'], max_deg=inp['max_deg'], trans_mm=inp['trans_mm'], scale=sc)
    ev = stored_in_pose(z, pair, sc)
    up, lp, ln = (np.asarray(z[k], np.float64) for k in (f'upper_{VARIANT}_p', f'lower_{VARIANT}_p', f'lower_{VARIANT}_n'))
    ln = ln / np.linalg.norm(ln, axis=1, keepdims=True)
    tree = cKDTree(lp)
    c0 = up.mean(0)
    rows = []
    for config, Ts in Ts_by_cfg.items():
        for k, T in enumerate(Ts):
            if not np.isfinite(T).all():
                continue
            A0 = rf.to_world(T, pair['N_ref'], pair['N_src'])
            for sname in settings:
                kw = ag.SETTINGS[sname]
                A, info = (A0, {}) if kw is None else rf.refine(up, lp, ln, A0, tree=tree, **kw)
                p = {**rf.DEFAULTS, **(kw or {})}
                e_data = rf.energy(up, lp, ln, A, A, tree, p, c0)[0]
                m = evaluate_pair(ev, rf.to_pred(A, pair['N_ref'], pair['N_src']), sc)
                rows.append({'set': name, 'config': config, 'setting': sname, 'k': k, 'e_data': e_data,
                             'iters': info.get('iters', 0), **m})
    return rows


if __name__ == '__main__':
    if '--variant' in sys.argv:
        i = sys.argv.index('--variant')
        VARIANT = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    assert VARIANT in ('full', 'cut'), VARIANT
    if VARIANT == 'cut':
        ag.run = run_variant
    ag.main()
