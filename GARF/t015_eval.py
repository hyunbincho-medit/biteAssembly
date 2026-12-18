"""T-015 평가: 체크포인트 하나 → osi 20단계 답 1개(seed 0) → 후처리 none / w07_a15_lp → full·cut 지표.

실행 (저장소 최상위에서, garf 환경):
  python GARF/t015_eval.py --exp_name t015_e002 --subset val
  python GARF/t015_eval.py --exp_name bite_garf_pub_ft --subset val --out_name ft_base      # 기준
  python GARF/t015_eval.py --exp_name t015_e006 --ckpt best_raw --subset val --out_name t015_e006_raw
결과: GARF/runs/t015/eval/{out_name}_{subset}/
  pred_{variant}.csv          세트별 예측 지표(후처리 전, eval_bite.py와 같은 열)와 예측 행렬
  rows_{variant}.csv          세트 × 후처리 설정별 지표 (refine/apply_garf.py와 같은 계산)
  summary.csv                 variant × setting 요약 (utf-8-sig)

- 입력 자세·점 수·지표는 infer_study.py·apply_garf.py와 같습니다. 생성 잡음은 variant마다 torch.manual_seed(--seed).
- 후처리는 refine/apply_garf.py의 SETTINGS와 bitedata.refine을 그대로 씁니다(수정 없음). full은 apply_garf.run과 같은 계산이고,
  cut은 같은 식을 저장된 cut 점(턱당 8,192점)에 적용합니다.
- 기존 결과 폴더(runs/eval, runs/eval/infer_study, refine/runs/apply)에는 쓰지 않습니다.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_bite import load_model  # noqa: E402
from garf_common import DEFAULT_INPUT, REPO_ROOT, RUNS_DIR, gt_floating_sets, predict_pairs  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from bitedata import refine as rf  # noqa: E402
from bitedata.metrics import evaluate_pair  # noqa: E402
from bitedata.monitor import INPUT_KEYS, evaluate_sets  # noqa: E402
from bitedata.poses import pose_rng, sample_pair, stored_in_pose  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

sys.path.insert(0, os.path.join(REPO_ROOT, 'refine'))
from apply_garf import SETTINGS  # noqa: E402

T015_DIR = os.path.join(RUNS_DIR, 't015')
G = {}


def refine_job(job):
    """apply_garf.run과 같은 계산 (variant만 선택 가능). job = (set, variant, T[4x4])."""
    name, variant, T = job
    inp, num_points, settings = G['inp'], G['num_points'], G['settings']
    sc = inp['scale_mm']
    z = np.load(os.path.join(inp['points_dir'], name + '.npz'))
    pair = sample_pair(z, pose_rng(name, inp['pose_seed']), num_points, cut_prob=1.0 if variant == 'cut' else 0.0,
                       rot_mode=inp['rot_mode'], max_deg=inp['max_deg'], trans_mm=inp['trans_mm'], scale=sc)
    ev = stored_in_pose(z, pair, sc)
    up, lp, ln = (np.asarray(z[k], np.float64) for k in (f'upper_{variant}_p', f'lower_{variant}_p', f'lower_{variant}_n'))
    ln = ln / np.linalg.norm(ln, axis=1, keepdims=True)
    tree = cKDTree(lp)
    c0 = up.mean(0)
    rows = []
    if not np.isfinite(T).all():
        return [{'set': name, 'setting': s, 'nan': True} for s in settings]
    A0 = rf.to_world(T, pair['N_ref'], pair['N_src'])
    for sname in settings:
        kw = SETTINGS[sname]
        A, info = (A0, {}) if kw is None else rf.refine(up, lp, ln, A0, tree=tree, **kw)
        p = {**rf.DEFAULTS, **(kw or {})}
        e_data = rf.energy(up, lp, ln, A, A, tree, p, c0)[0]
        m = evaluate_pair(ev, rf.to_pred(A, pair['N_ref'], pair['N_src']), sc)
        rows.append({'set': name, 'setting': sname, 'e_data': e_data, 'iters': info.get('iters', 0), **m})
    return rows


def summarize_rows(df, floating=()):
    """세트별 지표 → 보고 지표 한 줄. 정답 없이 계산하는 값만 (oracle 없음)."""
    ok = df[df['rmse_mm'].notna()] if 'rmse_mm' in df else df.iloc[:0]
    r = ok['rmse_mm']
    s = {'n': len(df), 'n_nan': int(len(df) - len(ok)),
         'rmse_median': r.median(), 'rmse_mean': r.mean(), 'rmse_p90': r.quantile(0.9), 'rmse_p95': r.quantile(0.95),
         'lt1': (r < 1).mean(), 'lt2': (r < 2).mean(), 'lt5': (r < 5).mean(), 'n_gt5': int((r > 5).sum() + len(df) - len(ok)),
         'rot_median': ok['rot_err_deg'].median(), 'trans_median': ok['trans_err_mm'].median(),
         'rot_gt90': (ok['rot_err_deg'] > 90).mean(),
         'pen_frac_median': ok['pred_pen_frac'].median(), 'signed_p01_median': ok['pred_signed_p01'].median(),
         'gt_pen_frac_median': ok['gt_pen_frac'].median(), 'gt_signed_p01_median': ok['gt_signed_p01'].median()}
    # 성공(<2mm) 세트에서 1% 지점이 -0.5mm보다 깊은 비율 (TASK 배경의 '파고듦' 지표와 같은 정의)
    succ = ok[r < 2]
    s['deep_p01_frac_succ'] = float((succ['pred_signed_p01'] < -0.5).mean()) if len(succ) else np.nan
    s['gt_deep_p01_frac_succ'] = float((succ['gt_signed_p01'] < -0.5).mean()) if len(succ) else np.nan
    nf = ok[~ok['set'].isin(floating)]['rmse_mm']
    s['rmse_median_nofloat'] = nf.median()
    s['n_nofloat'] = int((~df['set'].isin(floating)).sum())
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--ckpt', default='best', help='best | best_raw | last | 파일')
    ap.add_argument('--subset', default='val')
    ap.add_argument('--variants', default='full,cut')
    ap.add_argument('--settings', default='none,w07_a15_lp')
    ap.add_argument('--num_steps', type=int, default=20)
    ap.add_argument('--osi', type=int, default=1)
    ap.add_argument('--n_samples', type=int, default=1, help='답 개수 (첫 답만 평가. 10이면 infer_study와 같은 잡음 순서)')
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--out_name', default=None)
    a = ap.parse_args()

    import torch

    cfg_path = os.path.join(a.runs_dir, 'LOG', a.exp_name, 'bite_config.json')
    conf = json.load(open(cfg_path, encoding='utf-8')) if os.path.exists(cfg_path) else None
    inp = {k: conf['bite'][k] for k in INPUT_KEYS} if conf else dict(DEFAULT_INPUT)
    num_points = conf['flags']['num_points'] if conf else 2500
    ck_dir = os.path.join(a.runs_dir, 'saved_model', a.exp_name)
    ckpt = os.path.join(ck_dir, 'best_raw.ckpt') if a.ckpt == 'best_raw' else a.ckpt
    model, ck = load_model(ckpt, ck_dir)
    model = model.cuda().eval()
    split = pd.read_csv(inp['split_csv'], encoding='utf-8-sig')
    names = split.loc[split['split'] == a.subset, 'set'].tolist()
    if a.limit:
        names = names[:a.limit]
    out = os.path.join(T015_DIR, 'eval', f'{a.out_name or a.exp_name}_{a.subset}')
    os.makedirs(out, exist_ok=True)
    floating = gt_floating_sets(0.5, a.subset)
    settings = a.settings.split(',')
    meta = {'exp_name': a.exp_name, 'ckpt': ck, 'subset': a.subset, 'n_sets': len(names), 'num_points': num_points,
            'num_steps': a.num_steps, 'osi': bool(a.osi), 'n_samples': a.n_samples, 'seed': a.seed, 'input': inp,
            'settings': settings, 'n_floating': len(floating & set(names)),
            'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    print(f'체크포인트 {ck}, {a.subset} {len(names)}세트, 결과 {out}', flush=True)

    G.update(inp=inp, num_points=num_points, settings=settings)
    summ = []
    for variant in a.variants.split(','):
        torch.manual_seed(a.seed)
        t0 = time.time()
        rows = evaluate_sets(names, lambda pairs: predict_pairs(model, pairs, a.n_samples, a.num_steps, bool(a.osi))[0],
                             inp, num_points, cut_prob=1.0 if variant == 'cut' else 0.0, batch_size=a.batch_size)
        gen_sec = (time.time() - t0) / len(names)
        pred = pd.DataFrame(rows)
        pred.to_csv(os.path.join(out, f'pred_{variant}.csv'), index=False, encoding='utf-8-sig')
        jobs = []
        for r in rows:
            T = np.array([r[f'p{k:02d}'] for k in range(16)], np.float64).reshape(4, 4)
            jobs.append((r['set'], variant, T))
        t0 = time.time()
        with Pool(a.workers) as pool:
            rr = [x for xs in pool.imap(refine_job, jobs, chunksize=2) for x in xs]
        ref_sec = time.time() - t0
        df = pd.DataFrame(rr)
        df.to_csv(os.path.join(out, f'rows_{variant}.csv'), index=False, encoding='utf-8-sig')
        # 확인: setting none은 pred와 같은 값이어야 함
        nn = df[df['setting'] == 'none'].set_index('set')
        if len(nn):
            d = np.abs(nn.loc[pred['set'], 'rmse_mm'].values - pred['rmse_mm'].values)
            meta[f'check_none_vs_pred_{variant}'] = float(np.nanmax(d))
        for s in settings:
            sm = summarize_rows(df[df['setting'] == s], floating)
            sm.update({'variant': variant, 'setting': s, 'gen_sec_per_set': gen_sec, 'refine_sec': ref_sec})
            summ.append(sm)
            print(f'  {variant:4s} {s:11s} 중앙값 {sm["rmse_median"]:.3f}mm 평균 {sm["rmse_mean"]:.3f} p90 {sm["rmse_p90"]:.2f} '
                  f'<2mm {100 * sm["lt2"]:.1f}% >5mm {sm["n_gt5"]}건 회전 {sm["rot_median"]:.2f}° '
                  f'파고듦 p01<-0.5 {100 * sm["deep_p01_frac_succ"]:.0f}%', flush=True)
    pd.DataFrame(summ).to_csv(os.path.join(out, 'summary.csv'), index=False, encoding='utf-8-sig')
    meta['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    json.dump(meta, open(os.path.join(out, 'meta.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1,
              default=str)


if __name__ == '__main__':
    main()
