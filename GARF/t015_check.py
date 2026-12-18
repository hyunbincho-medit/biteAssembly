"""T-015 E001 점검: 첫 배치 손실(같은 seed)과 기하 손실 항 크기, 증강 그림.

실행 (저장소 최상위에서, garf 환경):
  PYTHONPATH=. python GARF/t015_check.py loss --code_dir GARF/runs/t015/code_orig --out a.json   # 원본 코드
  PYTHONPATH=. python GARF/t015_check.py loss --code_dir GARF --out b.json                       # 새 코드(옵션 끔)
  PYTHONPATH=. python GARF/t015_check.py loss --code_dir GARF --geo --out c.json                 # 기하 손실 항 크기
  PYTHONPATH=. python GARF/t015_check.py aug --out_dir GARF/runs/t015/aug_viz                    # 증강 그림
"""
import argparse
import hashlib
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def loss_check(a):
    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.abspath(a.code_dir))
    import garf_common as gc
    import lightning as L
    import numpy as np
    import torch
    print('garf_common:', gc.__file__)
    L.seed_everything(0, workers=True, verbose=False)
    model, _ = gc.build_denoiser(init_ckpt=os.path.join(REPO, a.init_ckpt))
    model.unfreeze_encoder(0.1)
    if a.geo:
        model.set_geo(monitor=True)
    model = model.cuda()
    model.train()
    ds = gc.BiteGarfDataset('train', 2500, cut_prob=0.5, limit=64)
    out = {'code_dir': a.code_dir, 'garf_common': gc.__file__, 'batches': []}
    for b in range(a.n_batches):
        batch = gc.collate([ds[i] for i in range(b * 8, b * 8 + 8)])
        h = hashlib.sha256(batch['pointclouds'].numpy().tobytes() + batch['quaternions'].numpy().tobytes()).hexdigest()
        batch = gc.to_device(batch, 'cuda')
        L.seed_everything(100 + b, verbose=False)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            o = model(batch)
            losses, counted = model._loss(batch, o)
        rec = {'batch_sha': h, 'names': batch['name'], 'counted': sorted(counted),
               **{k: float(v) for k, v in losses.items()}}
        if a.geo:
            from bite_models import geo_terms
            t = geo_terms(batch, o, model._last_sigmas, model.geo)
            rec['geo_per_sample'] = {k: [float(x) for x in v] for k, v in t.items()}
        out['batches'].append(rec)
        print({k: v for k, v in rec.items() if k not in ('names', 'geo_per_sample')}, flush=True)
    json.dump(out, open(a.out, 'w'), indent=1)


def aug_viz(a):
    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.join(REPO, 'GARF'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import garf_common as gc
    from bitedata import POINTS_DIR, SPLIT_CSV
    os.makedirs(a.out_dir, exist_ok=True)
    planes = gc.load_cut_planes()
    split = pd.read_csv(SPLIT_CSV, encoding='utf-8-sig')
    names = split.loc[split['split'] == 'train', 'set'].tolist()[:a.n_sets]
    rng = np.random.default_rng(0)
    stats = []
    for name in names:
        z = np.load(os.path.join(POINTS_DIR, name + '.npz'))
        lp, ln, up, un = (np.asarray(z[k], np.float64) for k in ('lower_full_p', 'lower_full_n', 'upper_full_p', 'upper_full_n'))
        p0, n, e1 = planes[name]
        n = n / np.linalg.norm(n)
        # 평면 좌표 확인: 하악·상악 점의 법선 방향 높이 (두 턱이 평면 양쪽에 놓이는지)
        hl, hu = (lp - p0) @ n, (up - p0) @ n
        e1 = e1 - (e1 @ n) * n
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        fig, ax = plt.subplots(1, 4, figsize=(16, 4))
        cases = [('원본', {}), ('반사', {'mirror': 1.0}), ('부분 both', {'partial': 1.0, 'keep': (0.4, 0.8)}),
                 ('부분 one', {'partial': 1.0, 'keep': (0.4, 0.8), 'partial_mode': 'one'})]
        for axi, (title, aug) in zip(ax, cases):
            L2, _, U2, _, info = gc.augment_jaws(lp, ln, up, un, rng, aug, planes[name]) if aug else (lp, ln, up, un, {})
            c = lp.mean(0)
            for P, col in ((L2, 'tab:blue'), (U2, 'tab:red')):
                q = P - c
                axi.scatter(q @ e1, q @ e2, s=0.3, c=col, alpha=0.4)
            axi.set_title(f'{title} {info} L{len(L2)} U{len(U2)}', fontsize=7)
            axi.set_aspect('equal')
        fig.suptitle(f'train #{names.index(name)}  height lower med {np.median(hl):.1f} upper med {np.median(hu):.1f} mm',
                     fontsize=8)
        fig.savefig(os.path.join(a.out_dir, f'aug_{names.index(name):02d}.png'), dpi=80)
        plt.close(fig)
        stats.append({'i': names.index(name), 'h_lower_med': float(np.median(hl)), 'h_upper_med': float(np.median(hu))})
    # 부분 증강의 남는 비율 분포 (train 앞 200세트, both)
    keeps = []
    for name in split.loc[split['split'] == 'train', 'set'].tolist()[:200]:
        z = np.load(os.path.join(POINTS_DIR, name + '.npz'))
        lp, ln, up, un = (np.asarray(z[k], np.float64) for k in ('lower_full_p', 'lower_full_n', 'upper_full_p', 'upper_full_n'))
        L2, _, U2, _, info = gc.augment_jaws(lp, ln, up, un, rng, {'partial': 1.0}, planes[name])
        keeps.append({'target': info['partial'], 'lower': len(L2) / len(lp), 'upper': len(U2) / len(up)})
    k = pd.DataFrame(keeps)
    res = {'plane_height': stats, 'keep_summary': k.describe().round(3).to_dict(),
           'upper_lt_2500': int((k['upper'] * 8192 < 2500).sum()), 'lower_lt_2500': int((k['lower'] * 8192 < 2500).sum())}
    json.dump(res, open(os.path.join(a.out_dir, 'aug_stats.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False)[:3000])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('loss')
    p.add_argument('--code_dir', default='GARF')
    p.add_argument('--init_ckpt', default='GARF/runs/saved_model/bite_garf_pub_ft/best.ckpt')
    p.add_argument('--n_batches', type=int, default=4)
    p.add_argument('--geo', action='store_true')
    p.add_argument('--out', required=True)
    p = sub.add_parser('aug')
    p.add_argument('--out_dir', default='GARF/runs/t015/aug_viz')
    p.add_argument('--n_sets', type=int, default=8)
    a = ap.parse_args()
    loss_check(a) if a.cmd == 'loss' else aug_viz(a)


if __name__ == '__main__':
    main()
