"""E092. Consider the earlier translation only after a reverse veto."""
from . import rim_envelope_t017 as first
from .quartile_relief_t017 import propose as translate


def propose(m,upper,lower,q,guard):
    result,action = first.propose(m,upper,lower,q,guard)
    if action!='reverse':
        return result,action
    alt,method = translate(m,upper,lower,q,guard)
    if not alt:
        return {},'reverse'
    if first.possible(upper,lower,alt['selected'],guard):
        return {},'rim'
    return alt,method
