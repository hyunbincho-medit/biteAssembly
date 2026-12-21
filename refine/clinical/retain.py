"""E009. Compare observed contact support before and after a release step."""
import numpy as np
from bitedata.refine import apply
from .baseline import rigid


def widths(points):
    if len(points)<3:
        return np.zeros(2)
    return np.linalg.svd(points-points.mean(0),compute_uv=False)[:2]/np.sqrt(len(points))


def decide(mesh, initial, baseline, proposal):
    if not all(rigid(x) for x in (initial,baseline,proposal)):
        raise ValueError('nonrigid input')
    q = apply(baseline, mesh.up)
    motion = np.sqrt(np.mean(np.sum((q-apply(initial,mesh.up))**2,axis=1)))
    if motion>1.8:
        return False,dict(reason='motion',motion=motion)
    ref,contact,_ = mesh.evaluate(baseline)
    new,candidate,_ = mesh.evaluate(proposal)
    ratio = int((contact & candidate).sum())/max(1,int(contact.sum()))
    a = widths(q[contact])
    b = widths(apply(proposal,mesh.up[candidate]))
    if new['suspected_mm2']>ref['suspected_mm2']:
        reason = 'penetration'
    elif ratio < .7:
        reason = 'contact_loss'
    elif (b<.75*a).any():
        reason = 'spread'
    else:
        reason = 'accept'
    return reason=='accept',dict(reason=reason,motion=motion,retained=ratio,
                                  area_before=ref['contact_mm2'],area_after=new['contact_mm2'])


def refine_pose(up,low,un,ln,mesh,initial):
    """Live path. No evaluation records are requested or read."""
    from .release import refine_pose as propose
    from .baseline import predict
    proposal,info = propose(up,low,un,ln,mesh.mask,mesh.lower,initial)
    if info.get('action')!='release':
        return proposal,info
    baseline,_ = predict(up,low,ln,initial)
    accept,details = decide(mesh,initial,baseline,proposal)
    return (proposal if accept else baseline),dict(action='release' if accept else 'baseline',gate=details)
