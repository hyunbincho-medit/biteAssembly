"""E034. Reuse the best exact distance across successive face groups."""
from copy import copy
import numpy as np
from .center_surface_t017 import CenterSurface, radius_limit


class IncumbentSurface(CenterSurface):
    def closest(self, points):
        from trimesh.triangles import closest_point
        best = np.full(len(points), np.inf)
        face = np.zeros(len(points), dtype=int)
        for ids, tree, radius in self.groups:
            # A face is contained in the ball around its centroid with radius
            # at most radius-2. A nearer face must intersect the incumbent ball.
            # Before the first hit keep E029's exact (also out-of-band) result.
            bound = np.minimum(radius, np.sqrt(best) + (radius-2.) + 1e-9)
            nearest = tree.query(points, distance_upper_bound=radius+1e-9)[0]
            active = np.flatnonzero(nearest <= bound)
            for start in range(0, len(active), 512):
                rows = active[start:start+512]
                limits = np.minimum(bound[rows], radius_limit(nearest[rows], radius))
                hits = tree.query_ball_point(points[rows], limits, return_sorted=True)
                sizes = np.fromiter(map(len, hits), dtype=np.intp, count=len(rows))
                used = np.flatnonzero(sizes)
                if not len(used):
                    continue
                j = ids[np.concatenate(hits).astype(np.intp)]
                self.pairs += len(j)
                q = np.repeat(points[rows], sizes, axis=0)
                values = np.empty(len(q))
                for a in range(0, len(q), 16384):
                    sl = slice(a, a+16384)
                    diff = q[sl] - closest_point(self.tri[j[sl]], q[sl])
                    values[sl] = np.einsum('ij,ij->i', diff, diff)
                starts = (np.cumsum(sizes)-sizes)[used]
                minima = np.minimum.reduceat(values, starts)
                target = rows[used]
                keep = minima < best[target]
                if not keep.any():
                    continue
                # Strict improvement across groups and first minimum within a group.
                winners = np.flatnonzero(values == np.repeat(minima, sizes[used]))
                first = np.searchsorted(winners, starts[keep])
                face[target[keep]] = j[winners[first]]
                best[target[keep]] = minima[keep]
        return np.sqrt(best), face


def refine_pose(mesh, low, ln, initial, guard):
    from .cached_surface_t017 import refine_pose as cached
    local = copy(mesh)
    local.lower = IncumbentSurface(mesh.lower)
    a, b, info = cached(local, low, ln, initial, guard)
    return a, b, dict(info, pairs=local.lower.pairs)
