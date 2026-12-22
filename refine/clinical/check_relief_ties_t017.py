from .test_relief_ties_t017 import OUT
from .check_relieve_t017 import verify


def check():
    data = verify(OUT,48)
    for key in ('before','after'):
        rows = [r[key] for r in data.values()]
        errors = {k:max(a['errors'].get(k,0) for a in rows) for k in ('shift','twist','contact')}
        changed = sum(a['changed'] for a in rows)
        flips = sum(a['flipped'] for a in rows)
        peak = max(a['max_distance_delta'] for a in rows)
        failed = [a for a in rows if max(a['errors'].values(),default=0.)>1.e-6]
        print(key,errors,'changed',changed,'flips',flips,'peak delta',peak,'failed',len(failed))
        if key=='before':
            assert failed and all(r['changed'] for r in failed) and peak<=1.e-7
        else:
            assert not failed and not changed and not flips
    return True


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('pass',check())
