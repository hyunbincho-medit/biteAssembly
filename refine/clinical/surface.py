"""Local point-to-triangle diagnostics, limited to 2 mm. Signs are only proxies."""
import numpy as np
from scipy.spatial import cKDTree
from trimesh.triangles import closest_point
from bitedata.refine import apply


def topology(v, f):
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(length[:, None], 1e-15)
    a, b = f, np.roll(f, -1, axis=1)
    key = np.minimum(a, b) * len(v) + np.maximum(a, b)
    _, inv, count = np.unique(key.ravel(), return_inverse=True, return_counts=True)
    balance = np.bincount(inv, weights=np.sign(a-b).ravel())
    good = ((count[inv] == 2) & (balance[inv] == 0)).reshape(-1, 3).all(1)
    return tri, normals, good & (length > 1e-12), length.sum() / 2


class Surface:
    def __init__(self, v, f):
        tri, self.n, self.good, self.area = topology(v, f)
        self.tri = tri
        centers = tri.mean(1)
        radii = np.linalg.norm(tri - centers[:, None], axis=2).max(1)
        # Each group uses a conservative radius bound, including long triangles.
        bins = np.ceil(np.log2(np.maximum(.25, radii)))
        self.groups = []
        for b in np.unique(bins):
            ids = np.flatnonzero(bins == b)
            self.groups.append((ids, cKDTree(centers[ids]), 2. + radii[ids].max() + 1e-9))

    def closest(self, points):
        d2 = np.full(len(points), np.inf)
        face = np.zeros(len(points), int)
        for ids, tree, radius in self.groups:
            for start in range(0, len(points), 64):
                block = points[start:start+64]
                hits = tree.query_ball_point(block, radius)
                sizes = np.array([len(x) for x in hits])
                starts = np.cumsum(sizes) - sizes
                used = np.flatnonzero(sizes)
                if not len(used):
                    continue
                j = ids[np.concatenate(hits).astype(int)]
                p = np.repeat(block, sizes, axis=0)
                diff = p - closest_point(self.tri[j], p)
                values = np.einsum('ij,ij->i', diff, diff)
                best = np.minimum.reduceat(values, starts[used])
                keep = best < d2[start + used]
                idx = start + used[keep]
                # First minimum per point, including exact ties.
                winners = np.flatnonzero(values == np.repeat(best, sizes[used]))
                first = np.searchsorted(winners, starts[used[keep]])
                face[idx] = j[winners[first]]
                d2[idx] = best[keep]
        return np.sqrt(d2), face


class Measure:
    def __init__(self, data, index):
        (upper, lower), (self.up, _), (self.un, _), _ = data
        self.lower = Surface(*lower)
        _, _, mask, self.area = topology(*upper)
        # Reconstruct the sampled face indices with the exact sampling RNG.
        from bitedata.sampling import face_normals_areas
        _, areas = face_normals_areas(*upper)
        valid = np.flatnonzero(areas > 0)
        rng = np.random.default_rng([17, index])
        self.mask = mask[rng.choice(valid, len(self.up), p=areas[valid]/areas[valid].sum())]

    def evaluate(self, pose):
        points = apply(pose, self.up)
        d, j = self.lower.closest(points)
        near = d <= 2
        n = self.lower.n[j]
        opposing = ((self.un @ pose[:3, :3].T) * n).sum(1) <= -.5
        valid = near & opposing & self.mask & self.lower.good[j]
        s = ((points - self.lower.tri[j, 0]) * n).sum(1)
        contact = valid & (d <= .3)
        pen = valid & (s < -.5)
        stats = dict(near=int(near.sum()), valid=int(valid.sum()),
                     unknown=1-valid.sum()/near.sum() if near.any() else None,
                     contact_mm2=self.area * contact.mean(), suspected_mm2=self.area * pen.mean(),
                     depth_mm=float(-s[pen].min()) if pen.any() else 0.,
                     d10_50_90=np.percentile(d[valid], [10, 50, 90]).tolist() if valid.any() else None,
                     signed10_50_90=np.percentile(s[valid], [10, 50, 90]).tolist() if valid.any() else None)
        return stats, contact, valid


def measure(data, i):
    u, l = data[-1]
    return Measure(data, i).evaluate(np.linalg.inv(l) @ u)[0]


if __name__ == '__main__':
    from .pilot import run, lock
    with lock():
        rows = run('E003', 'surface1', measure)
        print({k: np.median([r[k] for r in rows if r[k] is not None], axis=0).tolist()
               for k in rows[0]})
