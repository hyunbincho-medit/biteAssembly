"""E029. Tighten each Surface group query using an actual point on a face."""
from copy import copy

import numpy as np


def radius_limit(distance, radius):
    # The nearest center is on its own triangle. No face whose center is
    # farther than that distance plus the largest circumferential extent
    # in this group can improve or tie. Keep the original 1e-9 padding.
    return np.minimum(radius, distance + (radius - 2.0) + 1e-9)


class CenterSurface:
    def __init__(self, surface):
        self.tri, self.n, self.good = surface.tri, surface.n, surface.good
        self.groups = surface.groups
        self.pairs = 0

    def closest(self, points):
        from trimesh.triangles import closest_point
        d2 = np.full(len(points), np.inf)
        face = np.zeros(len(points), dtype=int)
        for ids, tree, radius in self.groups:
            # An unbounded query can be expensive for very far points.
            nearest = tree.query(points, distance_upper_bound=radius + 1e-9)[0]
            active = np.flatnonzero(np.isfinite(nearest))
            for start in range(0, len(active), 64):
                rows = active[start:start+64]
                block = points[rows]
                hits = tree.query_ball_point(block, radius_limit(nearest[rows], radius),
                                             return_sorted=True)
                sizes = np.array([len(x) for x in hits])
                used = np.flatnonzero(sizes)
                if not len(used):
                    continue
                starts = (np.cumsum(sizes) - sizes)[used]
                j = ids[np.concatenate(hits).astype(int)]
                self.pairs += len(j)
                p = np.repeat(block, sizes, axis=0)
                diff = p - closest_point(self.tri[j], p)
                values = np.einsum('ij,ij->i', diff, diff)
                best = np.minimum.reduceat(values, starts)
                target = rows[used]
                keep = best < d2[target]
                winners = np.flatnonzero(values == np.repeat(best, sizes[used]))
                first = np.searchsorted(winners, starts[keep])
                face[target[keep]] = j[winners[first]]
                d2[target[keep]] = best[keep]
        return np.sqrt(d2), face


def refine_pose(mesh, low, ln, initial, guard):
    from .cached_surface_t017 import refine_pose as cached
    local = copy(mesh)
    local.lower = CenterSurface(mesh.lower)
    a, b, info = cached(local, low, ln, initial, guard)
    return a, b, dict(info, pairs=local.lower.pairs)
