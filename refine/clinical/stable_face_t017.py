"""E040 local nearest-triangle search with stable ties for a fixed face order."""
import numpy as np
from trimesh.triangles import closest_point
from .center_surface_t017 import CenterSurface, radius_limit


class StableFace(CenterSurface):
    def closest(self, points):
        rank = np.full(len(points), np.inf)
        face = np.zeros(len(points), dtype=int)
        actual = rank.copy()
        for ids, tree, radius in self.groups:
            nearest = tree.query(points, distance_upper_bound=radius+1e-9)[0]
            active = np.flatnonzero(np.isfinite(nearest))
            for start in range(0, len(active), 128):
                rows = active[start:start+128]
                block = points[rows]
                hits = tree.query_ball_point(block, radius_limit(nearest[rows],radius)+1.1e-5,
                                             return_sorted=True)
                sizes = np.array([len(x) for x in hits])
                used = np.flatnonzero(sizes)
                if not len(used):
                    continue
                starts = (np.cumsum(sizes)-sizes)[used]
                j = ids[np.concatenate(hits).astype(int)]
                self.pairs += len(j)
                p = np.repeat(block, sizes, axis=0)
                diff = p-closest_point(self.tri[j],p)
                d2 = np.einsum('ij,ij->i', diff, diff)
                rounded = np.round(d2,10)
                best = np.minimum.reduceat(rounded, starts)
                winners = np.flatnonzero(rounded==np.repeat(best,sizes[used]))
                first = winners[np.searchsorted(winners,starts)]
                target = rows[used]
                keep = ((best<rank[target]) |
                        ((best==rank[target]) & (j[first]<face[target])))
                win = target[keep]
                rank[win] = best[keep]
                face[win] = j[first[keep]]
                actual[win] = d2[first[keep]]
        return np.sqrt(actual),face
