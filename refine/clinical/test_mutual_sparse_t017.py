"""Sparse lower samples only, preserve exact triangle geometry for acceptance."""
from unittest.mock import patch
import numpy as np
from . import test_mutual_t017 as probe


def run(period, divisor):
    mesh,low,ln = probe.flat(period)
    ids = np.random.default_rng(3801).choice(len(low),len(low)//divisor,replace=False)
    with patch.object(probe,'flat',return_value=(mesh,low[ids],ln[ids])):
        print('lower samples',len(ids),flush=True)
        probe.paired(period)


if __name__=='__main__':
    for divisor in (4,10):
        for period in (4.,5.):
            run(period,divisor)
