"""E104. Test mesh release on E098. Evaluate against references only after freezing."""
from collections import Counter
from pathlib import Path
import numpy as np
from . import penetration_eval_t017 as ev, penetration_preserve_t017 as algo, penetration_guard_t017 as original
from .stable_face_t017 import StableFace
from .surface import Measure
from .motion_guard import rigid
from bitedata.refine import apply

OUT=ev.ROOT/'E104/retain1'
def one(job):
    tag,i,*_=job
    tag=tag.removeprefix('extra_')
    row,data=ev.fetch((tag,i,*job[2:]))
    mesh=Measure((*data[:3],None),i)
    mesh.lower=StableFace(mesh.lower)
    _,(up,low),(_,ln),_=data
    def fraction(x):
        return ev.ref.contact_metrics(low,ln,x,scale=1.)['pen_frac']
    frozen=[]
    for c,t in zip(row['controls'],row['trials'],strict=True):
        q=np.array(t['result']['pose'])
        p,b,a,reason=algo.propose(mesh,np.array(c['initial']['pose']),q,fraction,ev.guard)
        assert rigid(p) and np.array_equal(q[:3,:3],p[:3,:3])
        assert np.linalg.norm(p[:3,3]-q[:3,3])<=.10000001
        if reason=='released':
            assert algo.safe(b,a) and not (b["contact"]&~a["contact"]).any()
        else:assert np.array_equal(q,p)
        frozen.append((t['level'],q,p,b,a,reason))
    gt=np.linalg.solve(data[-1][1],data[-1][0])
    truth=apply(gt,up)
    gtstate=algo.inspect(mesh,gt)
    gtmask=gtstate['contact']
    out=dict(gt=ev.measure(low,ln,truth),gap=ev.flags(tag,i),action={},pose={},mesh={})
    for k,q,p,b,a,reason in frozen:
        ev.guard()
        key='L'+str(k)
        prior=ev.score(data,gt,q,row['trials'][(0,4,6).index(k)]['result'])
        assert abs(ev.rms(b['x'],truth)-prior['rmse'])<1e-7
        overlap=int((gtmask&a['contact']).sum())
        rec=dict(rmse=ev.rms(a['x'],truth),lost=int(gtmask.sum())-overlap,
                 precision=overlap/int(a['contact'].sum()) if a['contact'].any() else None,
                 recall=overlap/int(gtmask.sum()) if gtmask.any() else None)
        score=ev.score(data,gt,p,rec)
        assert score['frac']<=prior['frac']+1e-12
        assert abs(ev.measure(low,ln,b['x'])['maximum']-prior['maximum'])<1e-9
        assert abs(int((gtmask&~b['contact']).sum())-prior['lost'])<=1
        out[key]=dict(prior=dict(prior,lost=int((gtmask&~b['contact']).sum())),trial=score)
        out['action'][key]=reason
        out['pose'][key]=p.tolist()
        out['mesh'][key]=[gtstate['peak'],b['peak'],a['peak']]
    return job[0],i,out

def summary(rows):
    report=ev.report(rows)
    delta={}
    for k in ('L0','L4','L6'):
        x=report['all'][k]
        def series(name,field):
            return np.array([r[k][name][field] for r in rows])
        a,b=series('prior','rmse'),series('trial','rmse')
        loss=series('trial','lost')-series('prior','lost')
        d=b-a
        m=np.asarray([r['mesh'][k] for r in rows])
        ci=np.percentile(np.random.default_rng(17).choice(d,(2000,len(d))).mean(1),[2.5,97.5])
        delta[k]=dict(actions=dict(Counter(r['action'][k] for r in rows)),
            rmse_delta=d.mean(),ci=ci.tolist(),worst=d.max(),ge05=int((d>=.5).sum()),
            new2=int(((a<=2)&(b>2)).sum()),new5=int(((a<=5)&(b>5)).sum()),
            more_lost=int((loss>0).sum()),less_lost=int((loss<0).sum()),
            peak_over02=(m>.2).sum(0).tolist(),peak_median=np.median(m,axis=0).tolist(),
            point_only=int(((series('prior','maximum')>.2)&(m[:,1]<=.2)).sum()))
    report['change']=delta
    return report

if __name__=='__main__':
    assert ev.digest(ev.OUT/'summary.json')=='95a6f33782d9d5db6538717525ad2afe8780f01b8136fd3d69f4fe43f0dfa553'
    assert (ev.OUT/'exit').read_text().strip()=='0'
    ranges=ev.RANGES+(('extra_screen',564,628),('extra_repeat',1764,1828))
    ev.execute(OUT,ranges,one,[Path(__file__),Path(algo.__file__),Path(original.__file__),Path(ev.__file__),Path(ev.ref.__file__)],6,summary)
