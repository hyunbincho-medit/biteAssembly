"""Cross-check clipped polygons against an independent distance oracle."""
import numpy as np
from trimesh.triangles import closest_point
from .rim_cone_t017 import closest,clip
from .test_rank_noise_t017 import guard


def run():
    rng = np.random.default_rng(91004)
    errors = []
    for i in range(512):
        guard()
        center = rng.normal(size=3)
        tri = rng.normal(size=(3,3))+center
        n = np.cross(tri[1]-tri[0],tri[2]-tri[0])
        n /= np.linalg.norm(n)
        # Force nonempty intersection by preserving a random interior point.
        known = rng.dirichlet(np.ones(3))@tri
        poly = tri
        for a in rng.normal(size=(5,3)):
            poly = clip(poly,a,known@a+rng.uniform(0,.5))
        assert len(poly)>=3
        fan = np.asarray([[poly[0],x,y] for x,y in zip(poly[1:-1],poly[2:])])
        expected = np.linalg.norm(closest_point(fan,np.zeros((len(fan),3))),axis=1).min()
        measured = np.linalg.norm(closest(poly,n))
        assert measured<=np.linalg.norm(known)+1e-9
        errors.append(abs(measured-expected))
    print(len(errors),'maximum distance error',max(errors))
    assert max(errors)<1e-7


if __name__=='__main__' and __debug__:
    run()
