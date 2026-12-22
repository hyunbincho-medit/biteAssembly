"""E031. Request another estimate without changing or excluding a pose."""
from math import isfinite


def warning(stats):
    area, pen = stats['contact_mm2'], stats['suspected_mm2']
    if not (isfinite(area) and isfinite(pen) and min(area,pen)>=0):
        return 'invalid'
    if area < 50:
        return 'weak'
    if pen >= 10:
        return 'penetration'
    return 'clear'


def test_bounds():
    for a,p,w in [(50,0,'clear'),(49.999,0,'weak'),(50,10,'penetration'),
                  (49,11,'weak'),(-1,0,'invalid'),(50,float('nan'),'invalid')]:
        assert warning(dict(contact_mm2=a,suspected_mm2=p))==w
