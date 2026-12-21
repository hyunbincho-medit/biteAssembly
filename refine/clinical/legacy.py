"""Check the unchanged T-007 processing path with a known perturbation on train."""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import resource

import numpy as np
from bitedata import CLEAN_DIR, extract_points, refine as rf
from bitedata.metrics import evaluate_pair
from bitedata.poses import pose_rng, sample_pair, stored_in_pose
from meditmesh import DEFAULT_DATA_ROOT
from refine import apply_garf as legacy
from .baseline import predict
from .pilot import ROOT, digest, inputs, perturb, save

OUT = ROOT/'E001/legacy1'


def independent(record, t):
    mm = np.diag([50.,50.,50.,1.])
    up, low = record['src_points']*50, record['ref_points']*50
    pred, info = predict(up, low, record['ref_normals'], mm@t@np.linalg.inv(mm))
    assert 'iters' in info
    return np.linalg.inv(mm)@pred@mm


def main():
    points = OUT/'points'
    points.mkdir(exist_ok=True)
    paths = inputs(8)
    params = Path(CLEAN_DIR)/'base_cut_params.csv'
    code = [Path(__file__),Path(__file__).with_name('baseline.py'),Path('refine/apply_garf.py'),
            Path('align/base_cut_apply.py'), *[Path('bitedata')/k for k in
            ('poses.py','metrics.py','extract_points.py','sampling.py','refine.py')]]
    manifest = dict(code={p.name:digest(p) for p in code}, params=digest(params),
                    inputs=[[digest(p) for p in pair] for pair in paths],
                    seed=0, full=True, n=8, model_points=2500, eval_points=8192, scale=50)
    assert manifest['inputs']==json.loads((OUT.parent/'audit1/manifest.json').read_text())['inputs']
    meta = OUT/'manifest.json'
    if meta.exists():
        assert json.loads(meta.read_text())==manifest
    else:
        save(meta,manifest)
    print(datetime.now(), os.getpid(), digest(meta),flush=True)
    extract_points._init(str(params),dict(out_dir=str(points),overwrite=False,seed=0,
                         n_points=8192,data_root=DEFAULT_DATA_ROOT))
    legacy.G.update(inp=dict(legacy.DEFAULT_INPUT,points_dir=str(points)),num_points=2500,
                    settings=['none','w07_a15_lp'])
    rows = []
    for i,pair in enumerate(paths):
        if (ROOT/'STOP').exists():
            raise SystemExit(75)
        name = pair[0].parent.name
        path = points/(name+'.npz')
        target = OUT/f'{i:04}.json'
        if target.exists():
            row = json.loads(target.read_text())
            assert digest(path)==row['points_hash']
        else:
            assert extract_points.process(name)['status'] in ('ok','skip')
            with np.load(path) as z:
                pair0 = sample_pair(z,pose_rng(name,0),2500,cut_prob=0.)
                ev = stored_in_pose(z,pair0)
                center = np.asarray(z['upper_full_p'],float).mean(0)
            a0 = perturb(center,4,'both',np.eye(3)[0],np.eye(3)[1])
            t = rf.to_pred(a0,pair0['N_ref'],pair0['N_src'])
            ref = legacy.run((name,{'synthetic':[t]}))
            assert [x['setting'] for x in ref]==['none','w07_a15_lp']
            blind = {k:v for k,v in ev.items() if k!='transform'}
            y = independent(blind,t)
            changed = independent(dict(blind,transform=np.full((4,4),np.nan)),t)
            assert np.array_equal(y,changed)
            diffs = [abs(r['rmse_mm']-evaluate_pair(ev,p)['rmse_mm']) for r,p in zip(ref,[t,y])]
            row = dict(none_error=diffs[0],w07_error=diffs[1],invariant=True,points_hash=digest(path))
            save(target,row)
        rows.append(row)
        print(datetime.now(),i+1,'/8',flush=True)
    report = {k:max(r[k] for r in rows) for k in ['none_error','w07_error']}
    print(report,flush=True)
    assert max(report.values())<1e-5
    save(OUT/'done.json',dict(n=8,finished=str(datetime.now()),manifest=digest(meta),
                              rss_kib=resource.getrusage(0).ru_maxrss,**report))


if __name__ == '__main__':
    with (OUT/'legacy.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
