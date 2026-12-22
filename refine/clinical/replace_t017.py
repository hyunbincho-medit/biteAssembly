"""E045. Only called after an E041 acceptance vetoed by E044."""
import numpy as np
from .rigid_vote_t017 import refine, StableFace, search, support, displacement
from .anchor_t017 import rotation_angle


def replace(mesh,initial,points,normals,surface,pose,prior,guard):
    guard()
    info = dict(action='rollback',reason='insufficient')
    if len(points)<1024:
        return prior,info
    lower = StableFace(surface)
    x,u = points[:512],normals[:512]
    target = refine(x,u,lower,pose,guard)
    if target is None:
        return prior,info
    options = [target]
    for phase in (0,15):
        seeds = search(x,u,lower,prior,phase,guard)
        if len(seeds)<3 or (len(seeds)>3 and seeds[2][0]==seeds[3][0]):
            return prior,info
        for _,seed in seeds[:3]:
            other = refine(x,u,lower,seed,guard)
            if other is None:
                return prior,info
            options.append(other)
    def scores(start):
        values = []
        for p in options:
            guard()
            values.append(support(points[start:],normals[start:],lower,p)[0])
        return values
    all_stats = scores(0)
    winner = max(range(len(options)),key=lambda j:all_stats[j]['score'])
    best = options[winner]
    distance = [displacement(points,best,p) for p in options]
    info.update(reason='ambiguous',index=winner,distances=distance,stats=all_stats)
    if distance[0]<2 or sum(t['score']==all_stats[winner]['score'] for t in all_stats)!=1:
        return prior,info
    info['remaining'] = scores(512)
    for stats in (all_stats,info['remaining']):
        z = stats[winner]
        if z['valid']<50 or z['contact']<18 or z['deep']!=0:
            return prior,info
        if any(t['score']>=.98*z['score'] for t,d in zip(stats,distance) if d>=2):
            return prior,info
    guard()
    old = mesh.evaluate(prior)[0]
    new,mask,_ = mesh.evaluate(best)
    info.update(reason='geometry',angle=rotation_angle(initial,best),
                motion=displacement(mesh.up,initial,best),valid=new['valid'],
                before=old['valid'],contact=float(new['contact_mm2']),count=int(mask.sum()),
                suspected=float(new['suspected_mm2']),depth=new['depth_mm'])
    if (info['angle']<=12 and info['motion']<=6 and info['count']>=18 and
            info['contact']>=100 and info['valid']>=info['before'] and
            info['suspected']==info['depth']==0):
        info.update(action='replace',reason='separated')
        return best,info
    return prior,info
