"""Aggregate completed, non-overlapping train subsets only."""
import json
from datetime import datetime
import sys
import numpy as np
from .pilot import ROOT, digest, save


def collect(tag):
    path = ROOT/'E003'/tag
    done = json.loads((path/'done.json').read_text())
    assert digest(path/'manifest.json')==done['manifest']
    meta = json.loads((path/'manifest.json').read_text())
    start = done.get('start',0)
    assert len(meta['inputs'])==done['n']
    rows = [json.loads((path/f'{i:04}.json').read_text()) for i in range(start,start+done['n'])]
    assert all(0<=r['valid']<=r['near']<=8192 and r['contact_mm2']>=0 for r in rows)
    return rows,[tuple(x) for x in meta['inputs']],done['manifest']


def summarize(tags):
    rows,inputs,sources = [],[],{}
    for tag in tags:
        r,h,sha = collect(tag)
        rows.extend(r)
        inputs.extend(h)
        sources[tag] = sha
    out = dict(n=len(rows),duplicate_file_pairs=len(inputs)-len(set(inputs)),sources=sources,
               no_valid=sum(not r['valid'] for r in rows),
               positive_pen=sum(r['suspected_mm2']>0 for r in rows),
               zero_contact=sum(r['contact_mm2']==0 for r in rows),
               peak_rss_kib=max(r['rss_kib'] for r in rows),
               unknown_pooled=1-sum(r['valid'] for r in rows)/sum(r['near'] for r in rows))
    for k in ['contact_mm2','suspected_mm2','unknown','near','valid','seconds','d10_50_90','depth_mm']:
        data = [r[k] for r in rows if r[k] is not None]
        out[k] = np.percentile(data,[10,50,90],axis=0).tolist() if data else None
    return out


if __name__ == '__main__':
    tag = sys.argv[1]
    tags = {'train100':['train100'],'train500':['train100','train500'],
            'remaining':['surface1','train100','train500','remaining']}[tag]
    results = summarize(tags)
    save(ROOT/'E003'/tag/'aggregate.json', results)
    print(datetime.now(),json.dumps(results))
