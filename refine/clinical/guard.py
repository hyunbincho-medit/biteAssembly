"""H4 pilot. This decision uses only independent geometry and the initial pose in mm."""
import numpy as np
from scipy.spatial import cKDTree
from bitedata.refine import apply
from .baseline import rigid


def decide(up, low, un, ln, initial, tree=None):
    if not rigid(initial):
        return dict(keep=True, reason='invalid_pose', support=0, penetration=0)
    q = apply(initial, up)
    d, j = (tree if tree is not None else cKDTree(low)).query(q)
    n = ln[j]
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    m = (un @ initial[:3, :3].T) / np.linalg.norm(un, axis=1, keepdims=True)
    opposing = (m*n).sum(1) <= -.5
    signed = ((q-low[j])*n).sum(1)
    support = int((opposing & (d<=1) & (np.abs(signed)<=.3)).sum())
    penetration = int((opposing & (d<=2) & (signed<-.5)).sum())
    keep = support >= 24 and penetration <= 4
    return dict(keep=keep, reason='supported' if keep else 'baseline',
                support=support, penetration=penetration)
