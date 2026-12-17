"""Generate a self-contained, validation-only qualitative review on its source server."""
import argparse
import base64
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from VoxelMIP.flow.cache import CACHE, DATA, N, SEED, cases, sha
from VoxelMIP.flow.data import random_pose
from VoxelMIP.followup.protocol import read, write, history
from meditmesh.reader import DEFAULT_DATA_ROOT, load_mesh

HERE = Path(__file__).resolve().parent
VIEWER = HERE.parents[1]/'bitedata/viewer'
LABELS = dict(frame='양악 증강 혼합',translation='이동 손실 ×3',large='큰 회전 확대',
              rotation='회전 손실',endpoint='표면 손실',late='후반 시점 강화',
              small='작은 회전 확대',freeze='인코더 고정',yaw='회전 일관성')


def read_results(path,mode):
    with np.load(path/mode/'results.npz',allow_pickle=False) as z:
        assert int(z['seed'])==SEED and len(z['names'])==428
        assert np.isfinite(z['metrics']).all() and np.isfinite(z['poses']).all()
        return {k:z[k] for k in ('names','metrics','poses')}


def models(run):
    base = run/'flow/full'
    epoch = read(base/'verified.json')['best_epoch']
    records = [('본 학습 · '+str(epoch)+' epoch',base,True)]
    for row in history(run/'study'):
        if 'trial' not in row:
            continue
        label = LABELS[row['factor']]+(' · 채택' if row['accepted'] else ' · 미채택')
        records.append((row['round'][6:8]+' '+label,run/'study'/row['round']/'candidate/eval',row['accepted']))
    return records


def choose(names,main,best,latest):
    # Shared draw is independent of scores on either host.
    picks = {}
    def take(order,k,reason):
        for i in order:
            if int(i) in picks:
                continue
            picks[int(i)] = reason
            k -= 1
            if not k:
                return
        raise ValueError('Too few cases')
    take(np.random.default_rng(20261218).permutation(len(names)),10,'공통 표본')
    x = main[best]['metrics'][:,2]
    take(x.argsort(),2,'낮은 오차')
    take(np.abs(x-np.median(x)).argsort(),2,'중앙값 부근')
    take((-x).argsort(),2,'높은 오차')
    delta = main[latest]['metrics'][:,2]-main[0]['metrics'][:,2]
    take(delta.argsort(),2,'변화 하위')
    take((-delta).argsort(),2,'변화 상위')
    assert len(picks)==20
    return picks


def mesh(v,f):
    # Vertex clustering only for rendering. Numbers use the original evaluation points.
    step = .43
    while True:
        bins = np.floor((v-v.min(0))/step).astype(np.int64)
        code = np.ravel_multi_index(bins.T,bins.max(0)+1)
        _,idx,count = np.unique(code,return_inverse=True,return_counts=True)
        idx = idx.ravel()
        if len(count)<48000:
            break
        step *= 1.2
    p = np.column_stack([np.bincount(idx,weights=a)/count for a in v.T])
    tri = idx[f]
    tri = tri[(tri!=np.roll(tri,1,axis=1)).all(axis=1)]
    _,unique = np.unique(np.sort(tri,axis=1),axis=0,return_index=True)
    tri = tri[unique]
    assert len(tri) and np.isfinite(p).all() and np.abs(p).max()<327
    binary = np.rint(p*100).astype('<i2').tobytes()+tri.astype('<u2').tobytes()
    return [len(p),base64.b64encode(gzip.compress(binary,compresslevel=3,mtime=0)).decode()]


def frame(row):
    q = np.asarray([row[f'lower_m{i}{j}'] for i in range(3) for j in range(3)]).reshape(3,3)
    if not np.isfinite(q).all() or abs(np.linalg.det(q)-1)>.01 or row.score_lower<.2:
        return np.eye(3)
    return Rotation.from_matrix(q).as_matrix()


def matrix(r,t):
    return np.column_stack([r,t]).ravel().tolist()


def example(i,name,reason,info,view,all_data):
    with np.load(CACHE/(name+'.npz')) as z:
        centers = np.stack([z['l_center'],z['u_center']])
        points = z['u'][N:].astype(float)
    assert len(points)==8192
    meshes = []
    for j,key in enumerate(('lower_file','upper_file')):
        v,f = load_mesh(Path(DEFAULT_DATA_ROOT)/name/info[key])
        np.testing.assert_allclose(v.mean(0),centers[j],atol=1e-5)
        meshes.append(mesh((v-centers[j])@view.T,f))
    delta = view@(centers[1]-centers[0])
    target = points@view.T+delta
    modes = []
    worst = 0.
    for mode,series in all_data.items():
        a,d,_,_ = random_pose(name,SEED,mode)
        back = view@a[0].T
        def mapped(r,t):
            return back@r@a[1]@view.T,back@(r@d[1]+t-d[0])
        pred = []
        for record in series:
            pose = record['poses'][i].astype(float)
            stats = record['metrics'][i]
            gt,shift = mapped(pose[12:21].reshape(3,3),pose[21:])
            np.testing.assert_allclose(gt,np.eye(3),atol=2e-6)
            np.testing.assert_allclose(shift,delta,atol=2e-5)
            r,t = mapped(pose[:9].reshape(3,3),pose[9:12])
            estimate = points@view.T@r.T+t
            rmse = np.mean(np.sum((estimate-target)**2,axis=1))**.5
            worst = max(worst,abs(rmse-float(stats[2])))
            pred.append(dict(pose=matrix(r,t),metrics=stats[:5].tolist()))
        modes.append(dict(input=matrix(*mapped(np.eye(3),np.zeros(3))),pred=pred))
    assert worst<.001, worst
    return dict(id=i+1,reason=reason,meshes=meshes,gt=matrix(np.eye(3),delta),modes=modes),worst


def build(run):
    records = models(run)
    source = {m:[read_results(p,m) for _,p,_ in records] for m in ['mix','independent']}
    main = source['mix']
    names = main[0]['names']
    table = cases().query("split=='val'")
    assert set(names)==set(table.index) and len(set(names))==428
    for series in source.values():
        for r in series:
            assert np.array_equal(r['names'],names)
            np.testing.assert_allclose(r['poses'][:,12:],series[0]['poses'][:,12:],atol=1e-5)
    align = pd.read_csv(DATA/'align_transforms_all.csv',index_col='set').loc[names]
    best = max(j for j,(_,_,ok) in enumerate(records) if ok)
    latest = best or len(records)-1
    picks = choose(names,main,best,latest)
    data = dict(arm=run.name[:2].upper(),best=best,contrast=latest,labels=[r[0] for r in records],
                averages=[[float(r['metrics'][:,2].mean()) for r in s] for s in source.values()],
                generated=datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z'),cases=[])
    errors = []
    for i,why in picks.items():
        name = names[i]
        item,err = example(i,name,why,table.loc[name],frame(align.loc[name]),source)
        data['cases'].append(item)
        errors.append(err)
        print('verified',len(errors),'of 20',flush=True)
    page = (HERE/'review_3d.html').read_text()
    for file in ['three.min.js','OrbitControls.js']:
        page = page.replace('/*'+file+'*/',(VIEWER/file).read_text().replace('</script','<\\/script'))
    payload = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    page = page.replace('/*VIEW_DATA*/null',payload)
    assert all(str(name) not in page for name in names if len(str(name))>12 and not str(name).isalnum())
    dest = run/'review_3d'
    dest.mkdir(exist_ok=True)
    output = dest/(data['arm']+'_review.html')
    tmp = output.with_suffix('.tmp')
    tmp.write_text(page,encoding='utf-8')
    tmp.replace(output)
    summary = dict(arm=data['arm'],generated=data['generated'],models=data['labels'],
                   selected=best,seed=SEED,count=len(errors),checks=len(errors)*len(records)*2,
                   input_hash=hashlib.sha256(str(list(picks)[:10]).encode()).hexdigest(),
                   max_rmse_difference_mm=max(errors),size=output.stat().st_size,sha=sha(output),
                   script=sha(__file__),template=sha(HERE/'review_3d.html'))
    write(dest/'verification.json',summary)
    print(summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    build(parser.parse_args().run)
