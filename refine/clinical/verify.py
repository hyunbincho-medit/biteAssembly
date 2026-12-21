"""Independent checks of the 2 mm bound and aggregate-only paired summaries."""
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from trimesh.proximity import closest_point_naive
from trimesh import Trimesh
from .pilot import ROOT, LEVELS, digest, save
from .surface import Surface
from .stress import starts


def test_surface():
    rng = np.random.default_rng(31)
    v = rng.uniform(-8, 8, (512, 3, 3))
    v[1:300, 1:] = v[1:300, :1] + .04 * rng.normal(size=(299, 2, 3))
    v = v.reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    points = np.vstack([rng.uniform(-10, 10, (256, 3)), v[:20]])
    mesh = Trimesh(v, f, process=False)
    d = Surface(v, f).closest(points)[0]
    ref = closest_point_naive(mesh, points)[1]
    np.testing.assert_allclose(np.minimum(d, 2), np.minimum(ref, 2), atol=1e-10, rtol=0)
    # Known signed height and an open border.
    plane = Surface(np.array([[0., 0, 0], [1., 0, 0], [0, 1., 0]]), np.array([[0, 1, 2]]))
    assert not plane.good.any()
    p = np.array([[.2, .2, 2], [.2, .2, -.5], [0, 0, 5]])
    np.testing.assert_allclose(np.minimum(plane.closest(p)[0], 2), [2., .5, 2.])
    print('surface distance checks', len(points)+3, 'max_abs',
          np.abs(np.minimum(d, 2)-np.minimum(ref, 2)).max())


def read(folder):
    meta = json.loads((folder/'done.json').read_text())
    assert digest(folder/'manifest.json') == meta['manifest']
    return [json.loads((folder/f'{i:04}.json').read_text()) for i in range(meta['n'])]


def summary(cases):
    a, b = (np.array([[r[key] for r in case] for case in cases]) for key in ('before', 'after'))
    delta = b-a
    idx = np.random.default_rng(17).integers(0, len(cases), size=(2000, len(cases)))
    def stats(x):
        return dict(median=np.median(x), mean=x.mean(), p90_95_99=np.percentile(x, [90,95,99]).tolist(),
                    over5=int((x>5).sum()), under1=(x<1).mean(), under2=(x<2).mean())
    def ci(fn):
        diff = fn(b[idx], axis=(1,2)) - fn(a[idx], axis=(1,2))
        return np.percentile(diff, [2.5, 97.5]).tolist()
    # The resampling unit is a case, even for repeated directions.
    flat = [r for case in cases for r in case]
    assert abs(statistics.mean(r['delta'] for r in flat)-delta.mean()) < 1e-9
    return dict(n=a.size, before=stats(a), after=stats(b), max_delta=delta.max(),
                improved=int((delta<0).sum()), worse=int((delta>0).sum()),
                ge05=int((delta>=.5).sum()), ge1=int((delta>=1).sum()),
                new5=int(((b>5)&(a<=5)).sum()), rescued5=int(((a>5)&(b<=5)).sum()),
                median_difference_ci=ci(np.median), mean_difference_ci=ci(np.mean),
                rot_median=np.median([r['rot_deg'] for r in flat]),
                over90=sum(r['rot_deg']>90 for r in flat),
                center_median=np.median([r['shift'] for r in flat]),
                median_sec=np.median([r['seconds'] for r in flat]),
                at_limit=sum(r['info'].get('iters')==30 for r in flat),
                fallback=sum('reason' in r['info'] for r in flat))


def contacts(rows):
    pre, post = ([r[k+'_surface'] for r in rows] for k in ['initial','final'])
    def med(values):
        return {k:statistics.median(x[k] for x in values) for k in
                ['contact_mm2', 'suspected_mm2', 'lost', 'added', 'retained', 'valid']}
    return dict(before=med(pre), after=med(post),
                pen_increase=sum(a['suspected_mm2'] < b['suspected_mm2'] for a,b in zip(pre,post)),
                contact_loss_increase=sum(a['lost'] < b['lost'] for a,b in zip(pre,post)))


def report(tag):
    d = ROOT/'E004'/tag
    records = read(d)
    surface = read(ROOT/'E003/surface1')
    assert len(records) == len(surface) == 8
    trials = [case['trials'] for case in records]
    for i, case in enumerate(trials):
        assert all(records[i]['gt'][k] == v for k,v in surface[i].items()
                   if k not in ('seconds', 'rss_kib'))
        expected = list(starts(i, tag=='directions1'))
        assert len(case)==len(expected)
        for r, (label, level, mode, _, _) in zip(case, expected):
            assert (r['label'], r['level'], r['mode']) == (label, level, mode)
            assert abs(r['delta'] - (r['after']-r['before'])) < 1e-12
            assert np.isfinite([r['before'], r['after']]).all()
            # RMS^2 = centroid shift^2 + centered rotation error^2.
            shift = 0 if mode == 'r' else LEVELS[level][0]
            assert r['before'] + 1e-8 >= shift
            if mode == 't':
                assert abs(r['before']-shift) < 1e-8
            assert np.isclose(np.linalg.det(np.array(r['final'])[:3,:3]), 1, atol=1e-5)
    def group(fn):
        return summary([[r for r in case if fn(r)] for case in trials])
    levels = sorted({r['level'] for r in trials[0]})
    out = {f'L{x}':group(lambda r: r['level']==x) for x in levels}
    out.update({m:group(lambda r: r['mode']==m) for m in ['t', 'r', 'both']})
    out['perturbed'] = group(lambda r:r['level']>0)
    worst = [max(case,key=lambda r:r['delta']) for case in trials]
    out['worst_per_case'] = contacts(worst)
    if 0 in levels:
        out['preservation'] = contacts([case[0] for case in trials])
    out['rss_kib'] = max(x['rss_kib'] for x in records)
    out['source'] = digest(d/'manifest.json')
    save(d/'summary.json',out)
    for k in [f'L{x}' for x in levels]+['perturbed', 't','r','both']:
        x = out[k]
        print(k, x['n'], *(round(x[j][p],4) for p in ['median','mean','over5'] for j in ['before','after']),
              x['ge05'], x['ge1'], round(x['max_delta'],4))
    for k in ('preservation','worst_per_case','perturbed','rss_kib'):
        if k in out:
            print(k, json.dumps(out[k],default=float))


if __name__ == '__main__':
    if sys.argv[1] == 'test':
        test_surface()
    elif sys.argv[1] in ('random1','directions1'):
        report(sys.argv[1])
