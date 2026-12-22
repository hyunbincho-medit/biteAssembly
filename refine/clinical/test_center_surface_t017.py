"""Seeded bounds test and direct comparison with Surface.closest."""
import numpy as np
from .center_surface_t017 import CenterSurface, radius_limit


def test_bound():
    rng = np.random.default_rng(29)
    for scale in (.1, 1., 10.):
        tri = rng.normal(size=(500, 3, 3))*scale
        c = tri.mean(1)
        r = np.linalg.norm(tri-c[:, None], axis=2).max()
        q = rng.normal(size=(200, 3))
        distances = np.linalg.norm(q[:, None]-c, axis=2)
        nearest = distances.min(1)
        reduced = radius_limit(nearest, 2.+r+1e-9)
        assert np.all(reduced <= 2.+r+1e-9)
        removed = (distances > reduced[:, None]) & (distances <= 2.+r+1e-9)
        assert np.all((distances-r > nearest[:, None])[removed])


def test_matches():
    from .surface import Surface
    rng = np.random.default_rng(29)
    count = 0
    for n in (1, 80, 600):
        tri = rng.normal(size=(n, 3, 3))*rng.choice([.05,.2,.6,2.5],size=(n,1,1))
        tri += rng.normal(size=(n, 1, 3))*2
        tri = np.concatenate([tri, tri[:1]])  # duplicate, tie goes to earlier face
        v = tri.reshape(-1, 3)
        source = Surface(v, np.arange(len(v)).reshape(-1, 3))
        opt = CenterSurface(source)
        points = np.vstack([v[:66],tri.mean(1),rng.normal(size=(513,3))*[3,3,6],
                            [[1000,0,0]],tri[0].mean(0)+[0,0,2.]])
        for _,tree,r in source.groups:
            points = np.vstack([points, tree.data[0]+[r,0,0]])
        a,j = source.closest(points)
        b,k = opt.closest(points)
        assert np.array_equal(a,b) and np.array_equal(j,k)
        total = sum(tree.query_ball_point(points,r,return_length=True).sum()
                    for _,tree,r in source.groups)
        assert 0 < opt.pairs <= total
        count += len(points)
        print(n, len(points), int(total), opt.pairs)
    print('matched', count)


if __name__ == '__main__':
    test_bound()
    test_matches()
