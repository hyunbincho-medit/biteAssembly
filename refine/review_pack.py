"""데이터 점검용 블라인드 검토 그림 (정적 PNG). 46번, 저장소 최상위에서 garf 환경(lz4·matplotlib·trimesh).

실행: python refine/review_pack.py --batch test
결과 (refine/runs/review/{batch}/, git 제외):
  page_XX.png   한 장에 6세트. 세트마다 자세 A, B를 [접촉 지도 | 앞뒤 단면(어금니) | 옆 단면 1 | 옆 단면 2]로 나란히.
                하나는 GT, 하나는 GARF 답(무작위 순서).
  sheet.csv     판정 기록지 (검토 번호, A 판정, B 판정, 메모). utf-8-sig
  key.csv       정답표 (검토 번호 → 세트, GT가 A/B 중 어느 쪽, 실패/대조군, GARF 오차). **판정이 끝날 때까지 열지 않습니다.**
  criteria.md   판정 기준 (보기 전에 정함)

- 그림에는 세트 이름 대신 검토 번호(R001…)만 씁니다. 지표·실패 여부도 넣지 않습니다.
- 원본 메쉬(meditmesh, GT 좌표 mm)를 씁니다. 하악은 두 자세에서 같고 상악만 다릅니다.
- 축: 교합평면 법선 n(하악→상악, base_cut_params), 하악 치아 띠(교합평면 아래 0~6mm 정점)를 교합평면에 투영한 주성분
  (가장 긴 쪽 = 좌우), 앞뒤 = n × 좌우(앞니 쪽을 +로 추정, 부분 스캔에서는 틀릴 수 있음). 단면 위치는 하악과 교합평면만으로 정하므로 A·B에서 같습니다.
- 단면(trimesh 평면 절단): 앞뒤 단면은 치아 띠 뒤 끝에서 앞쪽으로 25% 지점(어금니), 옆 단면은 뒤쪽 절반 치아의 좌·우 중앙.
- 접촉 지도: 상악 정점을 교합평면에 투영(아래에서 올려다본 모습)하고, 가장 가까운 하악 정점의 접평면까지 부호 거리로 색을 칠합니다.
- test 묶음: GARF(bite_garf_pub, 3모델 비교의 첫 번째 답) 실패(RMSE>5mm) 31세트 + 성공 세트 무작위 31세트(seed 0).
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bitedata import POINTS_DIR, REPO_ROOT  # noqa: E402
from bitedata.poses import pose_rng, sample_pair  # noqa: E402

font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'], 'axes.unicode_minus': False})
PARAMS = os.path.join(REPO_ROOT, 'data', 'eda_out', 'clean_all', 'base_cut_params.csv')
GARF_TEST = os.path.join(REPO_ROOT, 'RPF', 'runs', 'compare3', 'in', 'bite_garf_pub_k5_test_full.csv')
INK, LOWER = '#1f1f1f', '#b5b5b5'
UPPER = {'A': '#257de0', 'B': '#f47230'}
# 접촉 지도 구간 (mm): 뚫고 들어감 / 맞닿음 / 가까움 / 조금 떨어짐 / 멂
BINS = [(-np.inf, -0.3, '#d62728', '뚫고 들어감 (< -0.3)'), (-0.3, 0.3, '#1f1f1f', '맞닿음 (±0.3)'),
        (0.3, 1.0, '#2b6cb0', '0.3~1'), (1.0, 3.0, '#9cc3e6', '1~3'), (3.0, np.inf, '#e6e6e6', '> 3 mm')]
PER_PAGE = 6

CRITERIA = """# 판정 기준 (보기 전에 정함)

세트마다 자세 A와 B가 있습니다. 하나는 GT, 하나는 모델 답이며 어느 쪽인지는 모릅니다.
**A와 B 각각**에 대해 아래 셋 중 하나로 적습니다.

- **그럴듯함**: 실제 입을 다문 교합으로 볼 수 있음
- **이상함**: 실제 교합으로 볼 수 없음
- **모름**: 그림으로 판단할 수 없음

## '그럴듯함'의 조건 (모두 만족)
1. 접촉 지도에서 좌우 어금니 쪽 모두에 맞닿음(검은 점)이 있다. 한쪽이나 앞니만 닿지 않는다.
2. 뚫고 들어감(빨강)이 몇 군데 점 수준을 넘지 않는다.
3. 단면에서 위아래 치아 윤곽이 맞닿아 있다. 전체가 떨어져 있지 않고(접촉 지도가 모두 파랑·하늘색이면 벌어진 것),
   윤곽이 서로 겹쳐 파고들지 않는다.
4. 앞뒤 단면(어금니)에서 상악 어금니가 하악 어금니 위에 좌우로 치우치지 않고 놓인다(보통 상악이 볼 쪽으로 살짝 덮음).
5. 옆 단면에서 교두(뾰족한 곳)와 오목한 곳이 맞물린다. 교두끼리 맞닿아 들려 있거나 치아 반 개 이상 앞뒤로 밀려 있지 않다.

## 세트 전체 메모 (해당하면)
- 부분 스캔(한쪽 턱의 치아 일부가 없음), 치아가 거의 없음, 스캔 잡음이 커서 판단 어려움 등

## 판정 해석 (판정이 끝난 뒤 정답표와 맞춰 봄)
| GT | 모델 답 | 결론 |
|---|---|---|
| 그럴듯함 | 이상함 | 모델 오류 |
| 이상함 | 그럴듯함 | **GT 오류** (학습·평가에서 정리 후보) |
| 그럴듯함 | 그럴듯함 | 거의 같은 자세면 정상, 다르면 애매함(여러 위치 가능) |
| 이상함 | 이상함 | GT 오류 의심, 재확인 |
| 모름 | – | 애매함 |
"""


def T_of(row):
    return np.array([row[f'p{k:02d}'] for k in range(16)], np.float64).reshape(4, 4)


def apply(A, x):
    return x @ A[:3, :3].T + A[:3, 3]


def tooth_frame(lv, p0, n):
    """하악 정점과 교합평면으로 축과 단면 위치를 정합니다 (자세와 무관)."""
    n = n / np.linalg.norm(n)
    h = (lv - p0) @ n
    band = lv[(h < 0) & (h > -6)]
    q = (band - p0) - np.outer((band - p0) @ n, n)
    _, U = np.linalg.eigh(np.cov(q.T))
    lr = U[:, 2]
    ap = np.cross(n, lr)
    x, y = q @ lr, q @ ap
    lo_y, hi_y = np.percentile(y, [2, 98])
    w = lambda m: np.percentile(x[m], 95) - np.percentile(x[m], 5) if m.sum() > 20 else 0
    if w(y > hi_y - 0.25 * (hi_y - lo_y)) > w(y < lo_y + 0.25 * (hi_y - lo_y)):   # 앞니 쪽이 더 좁음 → +ap
        ap, y, lo_y, hi_y = -ap, -y, -hi_y, -lo_y
    back = y < lo_y + 0.5 * (hi_y - lo_y)
    sag = [np.median(x[back & (x > 0)]) if (back & (x > 0)).any() else 15.0,
           np.median(x[back & (x < 0)]) if (back & (x < 0)).any() else -15.0]
    return dict(n=n, lr=lr, ap=ap, p0=p0, ap_cut=lo_y + 0.25 * (hi_y - lo_y), sag=sag,
                xlim=(np.percentile(x, 1) - 4, np.percentile(x, 99) + 4), ylim=(lo_y - 4, hi_y + 4))


def section(mesh, origin, normal):
    import trimesh
    seg = trimesh.intersections.mesh_plane(mesh, normal, origin)
    return seg if len(seg) else np.zeros((0, 2, 3))


def build_test(out_dir, seed):
    g = pd.read_csv(GARF_TEST, encoding='utf-8-sig')
    fail = g[g.rmse_mm > 5]
    ok = g[g.rmse_mm <= 5].sample(len(fail), random_state=seed)
    rows = [dict(set=r['set'], group=grp, garf_rmse=r['rmse_mm'], garf_rot=r['rot_err_deg'], T=T_of(r))
            for grp, df in (('실패', fail), ('대조군', ok)) for _, r in df.iterrows()]
    rng = np.random.default_rng(seed)
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r['rid'] = f'R{i + 1:03d}'
        r['gt_is'] = 'A' if rng.random() < 0.5 else 'B'
        z = np.load(os.path.join(POINTS_DIR, r['set'] + '.npz'))
        pair = sample_pair(z, pose_rng(r['set'], 0), 2500, cut_prob=0.0)       # 3모델 비교와 같은 입력 자세
        r['A_model'] = np.linalg.inv(pair['N_ref']) @ r.pop('T') @ pair['N_src']
    return rows


def draw(rows, out_dir, prm):
    import trimesh
    from matplotlib.collections import LineCollection
    from meditmesh import load_set
    n_pages = (len(rows) + PER_PAGE - 1) // PER_PAGE
    for pg in range(n_pages):
        chunk = rows[pg * PER_PAGE:(pg + 1) * PER_PAGE]
        fig, axes = plt.subplots(len(chunk), 8, figsize=(30, 3.9 * len(chunk)), squeeze=False,
                                 gridspec_kw={'width_ratios': [1.25, 1.5, 1, 1] * 2})
        for i, r in enumerate(chunk):
            ms = load_set(r['set'], jaws=('upper', 'lower'))
            lv, lf = ms['lower']
            uv, uf = ms['upper']
            lower = trimesh.Trimesh(lv, lf, process=False)
            ln = lower.vertex_normals
            fr = tooth_frame(lv, prm.loc[r['set'], ['p0_x', 'p0_y', 'p0_z']].to_numpy(float),
                             prm.loc[r['set'], ['n_x', 'n_y', 'n_z']].to_numpy(float))
            n, lr, ap, p0 = fr['n'], fr['lr'], fr['ap'], fr['p0']
            tree = cKDTree(lv)
            side = {'A': np.eye(4) if r['gt_is'] == 'A' else r['A_model'],
                    'B': r['A_model'] if r['gt_is'] == 'A' else np.eye(4)}
            cuts = [('앞뒤 단면 (어금니)', p0 + fr['ap_cut'] * ap, ap, lr),
                    ('옆 단면 1', p0 + fr['sag'][0] * lr, lr, ap),
                    ('옆 단면 2', p0 + fr['sag'][1] * lr, lr, ap)]
            low_secs = [section(lower, o, nn) for _, o, nn, _ in cuts]
            for j, (lab, A) in enumerate(side.items()):
                u = apply(A, uv)
                upper = trimesh.Trimesh(u, uf, process=False)
                # 접촉 지도
                a = axes[i, 4 * j]
                d, idx = tree.query(u, distance_upper_bound=3.0)
                near = np.isfinite(d)
                s_ = np.full(len(u), np.inf)
                s_[near] = ((u[near] - lv[idx[near]]) * ln[idx[near]]).sum(1)
                q = u - p0
                h = q @ n
                show = h < 8                                     # 치아 쪽만 (상악 위쪽 몸통 제외)
                a.scatter(q[show & ~near] @ lr, q[show & ~near] @ ap, s=0.15, c='#ececec', linewidths=0, rasterized=True)
                for lo_b, hi_b, col, _ in BINS[::-1]:
                    m = show & near & (s_ >= lo_b) & (s_ < hi_b)
                    a.scatter(q[m] @ lr, q[m] @ ap, s=1.2 if col in ('#d62728', '#1f1f1f') else 0.3, c=col,
                              linewidths=0, rasterized=True)
                a.set_xlim(*fr['xlim']); a.set_ylim(*fr['ylim']); a.set_aspect('equal')
                a.set_title(f'{r["rid"]}  자세 {lab}: 접촉 지도', fontsize=11, color=INK, loc='left', fontweight='bold')
                # 단면
                for k, (cname, o, nn, xax) in enumerate(cuts):
                    a = axes[i, 4 * j + 1 + k]
                    for seg, col, lw in ((low_secs[k], LOWER, 1.4), (section(upper, o, nn), UPPER[lab], 1.4)):
                        if len(seg):
                            xy = np.stack([(seg - p0) @ xax, (seg - p0) @ n], -1)
                            a.add_collection(LineCollection(xy, colors=col, linewidths=lw))
                    a.axhline(0, color='#dddddd', lw=0.5, zorder=0)
                    a.set_xlim(*(fr['xlim'] if k == 0 else fr['ylim'])); a.set_ylim(-7, 7); a.set_aspect('equal')
                    a.set_title(f'자세 {lab}: {cname}', fontsize=10, color=INK, loc='left')
            for a in axes[i]:
                a.set_xticks([]); a.set_yticks([])
                for sp in a.spines.values():
                    sp.set_visible(False)
        handles = [Line2D([], [], color=LOWER, lw=2, label='하악'),
                   Line2D([], [], color=UPPER['A'], lw=2, label='상악 (자세 A)'),
                   Line2D([], [], color=UPPER['B'], lw=2, label='상악 (자세 B)')]
        handles += [Line2D([], [], ls='', marker='o', color=col, label=f'접촉 지도: {lab}') for _, _, col, lab in BINS]
        fig.suptitle(f'블라인드 검토 {pg + 1}/{n_pages}: 자세 A·B 중 하나는 GT, 하나는 모델 답 (순서 무작위). '
                     '단면은 교합평면 ±7mm, 단위 mm. 접촉 지도: 상악 치아를 아래에서 본 모습',
                     y=0.999, fontsize=13, color=INK)
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.985), ncol=8, frameon=False, fontsize=11)
        plt.tight_layout(rect=(0, 0, 1, 0.965))
        out = os.path.join(out_dir, f'page_{pg + 1:02d}.png')
        plt.savefig(out, dpi=72)
        plt.close(fig)
        print(out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', default='test')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(REPO_ROOT, 'refine', 'runs', 'review'))
    a = ap.parse_args()
    out_dir = os.path.join(a.out, a.batch)
    os.makedirs(out_dir, exist_ok=True)
    prm = pd.read_csv(PARAMS, encoding='utf-8-sig').set_index('set')
    if a.batch == 'test':
        rows = build_test(out_dir, a.seed)
    else:
        raise SystemExit(f'묶음 {a.batch}는 아직 없습니다')
    key = pd.DataFrame([{k: v for k, v in r.items() if k != 'A_model'} for r in rows])
    key = key[['rid', 'set', 'gt_is', 'group', 'garf_rmse', 'garf_rot']]
    key.to_csv(os.path.join(out_dir, 'key.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame({'검토 번호': key.rid, '자세 A (그럴듯함/이상함/모름)': '', '자세 B (그럴듯함/이상함/모름)': '',
                  '메모': ''}).to_csv(os.path.join(out_dir, 'sheet.csv'), index=False, encoding='utf-8-sig')
    open(os.path.join(out_dir, 'criteria.md'), 'w', encoding='utf-8').write(CRITERIA)
    draw(rows, out_dir, prm)


if __name__ == '__main__':
    main()
