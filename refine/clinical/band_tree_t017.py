"""E024. Private nearest-neighbour adapter for the strict band mask in rf.refine."""
import numpy as np


class BandTree:
    def __init__(self,lower,band):
        from scipy.spatial import cKDTree
        if not np.isfinite(band) or band<=0 or len(lower)==0:
            raise ValueError('empty tree or invalid band')
        self.tree = cKDTree(lower)
        # Include one representable step beyond the strict cutoff.
        self.radius = float(np.nextafter(float(band),np.inf))

    def query(self,q):
        d,j = self.tree.query(q,distance_upper_bound=self.radius)
        # rf.signed indexes every row before rf.refine masks d >= band.
        # Do not expose this adapter to consumers that need far-point normals.
        return d,np.where(np.isfinite(d),j,0)


def predict(up,low,ln,seed):
    from bitedata.refine import refine
    from .baseline import W07,rigid
    if not rigid(seed):
        return seed.copy(),dict(reason='invalid_input')
    lengths = np.linalg.norm(ln,axis=1,keepdims=True)
    if not np.all(lengths>0):
        return seed.copy(),dict(reason='invalid_normal')
    tree = BandTree(low,W07['band'])
    pose,info = refine(up,low,ln/lengths,seed,tree=tree,**W07)
    if not rigid(pose):
        return seed.copy(),dict(reason='invalid_output')
    return pose,info
